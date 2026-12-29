# SPDX-License-Identifier: Apache-2.0

import json
import threading
import time
import uuid

import grpc
import pyarrow.dataset as ds
import pyspark.sql.connect.functions as F  # noqa: N812
import pytest
from google.rpc.error_details_pb2 import ErrorInfo
from grpc_status import rpc_status
from pyspark.errors.exceptions.connect import SparkConnectGrpcException
from pyspark.sql import SparkSession
from pyspark.sql.connect import proto as pb
from pyspark.sql.datasource import DataSource, DataSourceReader
from pyspark.sql.types import Row

from pysail.spark import SparkConnectServer
from pysail.testing.spark.session import patch_spark_connect_session, spark_session_factory


@pytest.fixture(scope="module")
def fail():
    @F.udf("long")
    def _fail(_value):
        msg = "expected failure"
        raise RuntimeError(msg)

    return _fail


@pytest.mark.spark(skip_if_jvm=True, reason="Tests Sail execution error handling without reattachment")
@pytest.mark.spark(cross_version=True)
def test_execution_error_without_reattachment(remote, fail):
    """Error handling for reattachable execution (the default) is exercised frequently in other tests.
    This test ensures that the error can still be propagated for (non-default) non-reattachable execution.
    """
    with spark_session_factory(remote) as sessions:
        spark = sessions.create()
        spark._client.disable_reattachable_execute()  # noqa: SLF001
        with pytest.raises(SparkConnectGrpcException, match="expected failure"):
            spark.range(1).select(fail("id")).write.format("noop").mode("overwrite").save()
        with pytest.raises(SparkConnectGrpcException, match="expected failure"):
            spark.range(1).select(fail("id")).collect()


@pytest.fixture
def raw_execution(spark):
    client = spark.client
    stub = client._stub  # noqa: SLF001
    request = client._execute_plan_request_with_metadata()  # noqa: SLF001
    request.operation_id = str(uuid.uuid4())
    request.request_options.add().reattach_options.reattachable = True
    metadata = client._builder.metadata()  # noqa: SLF001
    try:
        yield stub, request, metadata
    finally:
        stub.ReleaseExecute(
            pb.ReleaseExecuteRequest(
                session_id=request.session_id,
                user_context=request.user_context,
                operation_id=request.operation_id,
                release_all=pb.ReleaseExecuteRequest.ReleaseAll(),
            ),
            metadata=metadata,
        )


def _assert_reattach_error(stub, request, metadata, condition, handle, sql_state):
    with pytest.raises(grpc.RpcError) as exc:
        list(stub.ReattachExecute(request, metadata=metadata))
    assert exc.value.code() == grpc.StatusCode.INTERNAL
    status = rpc_status.from_call(exc.value)
    # PySpark checks the status message to decide whether it can retry ExecutePlan.
    assert status.message.startswith(f"[{condition}]")
    info = ErrorInfo()
    assert status.details[0].Unpack(info)
    assert info.reason == "org.apache.spark.SparkSQLException"
    assert info.metadata["errorClass"] == condition
    assert json.loads(info.metadata["messageParameters"]) == {"handle": handle}
    assert info.metadata["sqlState"] == sql_state


def test_reattach_does_not_create_a_missing_session(raw_execution):
    stub, request, metadata = raw_execution
    reattach = pb.ReattachExecuteRequest(
        session_id=str(uuid.uuid4()),
        user_context=request.user_context,
        operation_id=request.operation_id,
    )
    # The client sends the operation again after SESSION_NOT_FOUND. Without a server session ID the
    # server could not refuse that copy, although the operation may have run before a restart.
    _assert_reattach_error(
        stub, reattach, metadata, "INVALID_HANDLE.OPERATION_ABANDONED", request.operation_id, "HY000"
    )
    if not hasattr(reattach, "client_observed_server_side_session_id"):
        return
    reattach.client_observed_server_side_session_id = str(uuid.uuid4())
    # A second attempt must still see a missing session.
    for _ in range(2):
        _assert_reattach_error(
            stub, reattach, metadata, "INVALID_HANDLE.SESSION_NOT_FOUND", reattach.session_id, "08003"
        )


def test_reattach_unknown_operation(raw_execution):
    stub, request, metadata = raw_execution
    reattach = pb.ReattachExecuteRequest(
        session_id=request.session_id,
        user_context=request.user_context,
        operation_id=request.operation_id,
    )
    # The client did not name the server session, so the operation may have run before a restart.
    _assert_reattach_error(
        stub, reattach, metadata, "INVALID_HANDLE.OPERATION_ABANDONED", request.operation_id, "HY000"
    )
    if not hasattr(reattach, "client_observed_server_side_session_id"):
        return
    version = stub.AnalyzePlan(
        pb.AnalyzePlanRequest(
            session_id=request.session_id,
            user_context=request.user_context,
            spark_version=pb.AnalyzePlanRequest.SparkVersion(),
        ),
        metadata=metadata,
    )
    reattach.client_observed_server_side_session_id = version.server_side_session_id
    _assert_reattach_error(
        stub, reattach, metadata, "INVALID_HANDLE.OPERATION_NOT_FOUND", request.operation_id, "HY000"
    )


@pytest.mark.parametrize("plan_kind", ["sql_query", "sql_command", "relation"])
def test_completed_execution_responses_can_be_replayed(spark, raw_execution, plan_kind):
    stub, request, metadata = raw_execution
    view = f"replay_{uuid.uuid4().hex}"
    if plan_kind == "sql_query":
        request.plan.command.sql_command.sql = "SELECT 1 AS value"
    elif plan_kind == "sql_command":
        request.plan.command.sql_command.sql = f"CREATE TEMPORARY VIEW {view} AS SELECT 1 AS value"
    else:
        request.plan.root.range.CopyFrom(pb.Range(start=0, end=3, step=1, num_partitions=1))
    reattach = pb.ReattachExecuteRequest(
        session_id=request.session_id,
        user_context=request.user_context,
        operation_id=request.operation_id,
    )
    try:
        responses = list(stub.ExecutePlan(request, metadata=metadata))
        assert responses[-1].HasField("result_complete")
        assert len({response.response_id for response in responses}) == len(responses)
        assert all(response.session_id == request.session_id for response in responses)
        assert all(response.operation_id == request.operation_id for response in responses)
        if plan_kind.startswith("sql_"):
            assert any(response.HasField("sql_command_result") for response in responses)
        else:
            assert any(response.HasField("arrow_batch") for response in responses)

        # A completed operation retains both the payloads and their response IDs.
        assert list(stub.ReattachExecute(reattach, metadata=metadata)) == responses
        assert list(stub.ReattachExecute(reattach, metadata=metadata)) == responses

        stub.ReleaseExecute(
            pb.ReleaseExecuteRequest(
                session_id=request.session_id,
                user_context=request.user_context,
                operation_id=request.operation_id,
                release_until=pb.ReleaseExecuteRequest.ReleaseUntil(response_id=responses[0].response_id),
            ),
            metadata=metadata,
        )
        reattach.last_response_id = responses[0].response_id
        assert list(stub.ReattachExecute(reattach, metadata=metadata)) == responses[1:]
        assert list(stub.ReattachExecute(reattach, metadata=metadata)) == responses[1:]
        reattach.last_response_id = responses[-1].response_id
        assert list(stub.ReattachExecute(reattach, metadata=metadata)) == []

        # Replaying a command must not execute its side effects again.
        if plan_kind == "sql_command":
            assert spark.table(view).collect() == [Row(value=1)]
        stub.ReleaseExecute(
            pb.ReleaseExecuteRequest(
                session_id=request.session_id,
                user_context=request.user_context,
                operation_id=request.operation_id,
                release_all=pb.ReleaseExecuteRequest.ReleaseAll(),
            ),
            metadata=metadata,
        )
        # The operation has run, so the client must not send it again.
        _assert_reattach_error(
            stub, reattach, metadata, "INVALID_HANDLE.OPERATION_ABANDONED", request.operation_id, "HY000"
        )
    finally:
        if plan_kind == "sql_command":
            spark.sql(f"DROP VIEW IF EXISTS {view}")


def test_sql_query_recovers_when_completion_response_is_lost(spark, monkeypatch):
    stub = spark.client._stub  # noqa: SLF001
    execute_plan = stub.ExecutePlan
    dropped = []

    def execute_without_sql_completion(request, **kwargs):
        responses = execute_plan(request, **kwargs)
        if not (request.plan.HasField("command") and request.plan.command.HasField("sql_command")):
            return responses

        def without_completion():
            try:
                for response in responses:
                    if response.HasField("result_complete"):
                        dropped.append(response.response_id)
                        return
                    yield response
            finally:
                responses.cancel()

        return without_completion()

    monkeypatch.setattr(stub, "ExecutePlan", execute_without_sql_completion)
    rows = spark.sql(
        "SELECT COUNT(DISTINCT *) AS n FROM VALUES (1, 1.0, 'a'), (2, 2.0, 'b'), (1, 1.0, 'a') AS t(a, b, c)"
    ).collect()
    assert rows == [Row(n=2)]
    assert len(dropped) == 1


def test_sql_query_without_reattachment_has_no_completion_response(raw_execution):
    stub, request, metadata = raw_execution
    request.request_options.clear()
    request.plan.command.sql_command.sql = "SELECT 1 AS value"
    responses = list(stub.ExecutePlan(request, metadata=metadata))
    assert any(response.HasField("sql_command_result") for response in responses)
    assert not any(response.HasField("result_complete") for response in responses)


class _ConnectionLostError(grpc.RpcError):
    """The error of a connection that was lost before the first response."""

    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return "the connection was lost"

    def trailing_metadata(self):
        return ()


def _wait_until(condition):
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "the command did not start"
        time.sleep(0.05)


def test_query_is_sent_again_when_its_request_is_lost(spark, monkeypatch):
    stub = spark.client._stub  # noqa: SLF001
    execute_plan = stub.ExecutePlan
    operations = []

    def lose_the_first_request(request, **kwargs):
        operations.append(request.operation_id)
        if len(operations) > 1:
            return execute_plan(request, **kwargs)

        def responses():
            raise _ConnectionLostError
            yield

        return responses()

    monkeypatch.setattr(stub, "ExecutePlan", lose_the_first_request)
    assert spark.range(6).count() == 6
    assert len(operations) == 2
    assert len(set(operations)) == 1


def test_interrupted_command_is_not_sent_again(spark, tmp_path):
    # A command has no response before it is complete, so the client cannot tell from
    # the responses whether the server has started it.
    runs = tmp_path / "runs"

    @F.udf("long")
    def slow(value):
        with runs.open("a") as f:
            f.write("run\n")
        time.sleep(5)
        return value

    errors = []

    def write():
        try:
            spark.range(1).select(slow("id")).write.format("noop").mode("overwrite").save()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    thread = threading.Thread(target=write)
    thread.start()
    _wait_until(runs.exists)
    assert spark.interruptAll()
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert len(errors) == 1
    assert runs.read_text() == "run\n"


def test_command_is_not_sent_again_while_it_is_planned(spark, tmp_path, monkeypatch):
    planning = tmp_path / "planning"
    runs = tmp_path / "runs"

    class SlowReader(DataSourceReader):
        def read(self, partition):  # noqa: ARG002
            with runs.open("a") as f:
                f.write("run\n")
            yield (1,)

    class SlowDataSource(DataSource):
        @classmethod
        def name(cls):
            return "slow_to_plan"

        def schema(self):
            planning.touch()
            time.sleep(5)
            return "id long"

        def reader(self, schema):  # noqa: ARG002
            return SlowReader()

    stub = spark.client._stub  # noqa: SLF001
    execute_plan = stub.ExecutePlan
    calls = []

    def lose_the_first_connection(request, **kwargs):
        # The server does not notice the loss, so the call stays open.
        calls.append(execute_plan(request, **kwargs))
        if len(calls) > 1:
            return calls[-1]

        def responses():
            _wait_until(planning.exists)
            raise _ConnectionLostError
            yield

        return responses()

    spark.dataSource.register(SlowDataSource)
    source = spark.read.format("slow_to_plan").load()
    monkeypatch.setattr(stub, "ExecutePlan", lose_the_first_connection)
    # The client does not retry this error. It releases the operation instead,
    # which ends the command before it runs.
    with pytest.raises(SparkConnectGrpcException, match="task is still preparing"):
        source.write.format("noop").mode("overwrite").save()
    assert len(calls) == 1
    with pytest.raises(grpc.RpcError, match="operation interrupted"):
        list(calls[0])
    assert not runs.exists()


def test_first_command_is_not_sent_again_after_a_restart(tmp_path, monkeypatch):
    # The first operation of a session does not name the server session, so the new server
    # cannot tell that the operation ran on the server before the restart.
    output = tmp_path / "output"
    server = SparkConnectServer("127.0.0.1", 0)
    server.start(background=True)
    servers = [server]
    _, port = server.listening_address
    spark = SparkSession.builder.remote(f"sc://localhost:{port}").create()
    patch_spark_connect_session(spark)
    stub = spark.client._stub  # noqa: SLF001
    execute_plan = stub.ExecutePlan
    requests = []

    def restart_before_the_first_response(request, **kwargs):
        requests.append(request)
        if len(requests) > 1:
            return execute_plan(request, **kwargs)

        def responses():
            list(execute_plan(request, **kwargs))
            servers[0].stop()
            server = SparkConnectServer("127.0.0.1", port)
            server.start(background=True)
            servers.append(server)
            raise _ConnectionLostError
            yield

        return responses()

    monkeypatch.setattr(stub, "ExecutePlan", restart_before_the_first_response)
    try:
        with pytest.raises(SparkConnectGrpcException, match="OPERATION_ABANDONED"):
            spark.range(1).write.parquet(str(output), mode="append")
        assert not requests[0].client_observed_server_side_session_id
        assert ds.dataset(output).count_rows() == 1
    finally:
        spark.stop()
        servers[-1].stop()


def test_command_runs_once_when_its_delayed_request_arrives(spark, tmp_path, monkeypatch):
    output = tmp_path / "output"
    stub = spark.client._stub  # noqa: SLF001
    execute_plan = stub.ExecutePlan
    requests = []

    def delay_the_first_request(request, **kwargs):
        requests.append(request)
        if len(requests) > 1:
            # The client has reattached and got no operation, and now the first request arrives.
            list(execute_plan(requests[0], **kwargs))
            return execute_plan(request, **kwargs)

        def responses():
            raise _ConnectionLostError
            yield

        return responses()

    monkeypatch.setattr(stub, "ExecutePlan", delay_the_first_request)
    with pytest.raises(SparkConnectGrpcException, match="OPERATION_ALREADY_EXISTS"):
        spark.range(1).write.parquet(str(output), mode="append")
    assert len(requests) == 2
    assert ds.dataset(output).count_rows() == 1


def test_operation_id_must_be_a_uuid(raw_execution):
    stub, request, metadata = raw_execution
    request.operation_id = "operation"
    request.plan.command.sql_command.sql = "SELECT 1 AS value"
    with pytest.raises(grpc.RpcError, match="INVALID_HANDLE.FORMAT"):
        list(stub.ExecutePlan(request, metadata=metadata))


def test_non_reattachable_execution_is_removed_after_completion(spark, raw_execution):
    stub, request, metadata = raw_execution
    request.request_options.clear()
    request.plan.root.range.CopyFrom(pb.Range(start=0, end=3, step=1, num_partitions=1))
    responses = list(stub.ExecutePlan(request, metadata=metadata))
    assert any(response.HasField("arrow_batch") for response in responses)
    assert spark.interruptOperation(request.operation_id) == []


def test_detached_timeout_is_static(remote):
    key = "spark.connect.execute.manager.detachedTimeout"
    with spark_session_factory(remote) as sessions:
        spark = sessions.create()
        default = spark.conf.get(key)
        assert not spark.conf.isModifiable(key)
        with pytest.raises(SparkConnectGrpcException, match="CANNOT_MODIFY_STATIC_CONFIG"):
            spark.conf.set(key, "5s")
        with pytest.raises(SparkConnectGrpcException, match="CANNOT_MODIFY_STATIC_CONFIG"):
            spark.conf.unset(key)
        with pytest.raises(SparkConnectGrpcException, match="CANNOT_MODIFY_STATIC_CONFIG"):
            spark.sql(f"RESET {key}").collect()
        spark.sql("RESET").collect()
        assert spark.conf.get(key) == default
