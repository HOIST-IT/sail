# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: S608
"""The snapshot a write's caller expects, from a write option or the session."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from time import monotonic, sleep

import pytest
from pyspark.errors import AnalysisException
from pyspark.sql import functions as F  # noqa: N812

from pysail.testing._dev.spark.steps.iceberg import _current_snapshot, _find_latest_metadata
from pysail.testing.spark.utils.sql import escape_sql_string_literal

_SCHEMA = "id BIGINT, category STRING, value BIGINT"
_SESSION_EXPECTED_SNAPSHOT = "spark.sail.iceberg.expected-snapshot-id"
_SESSION_RUN_ID = "spark.sql.iceberg.snapshot-property.run-id"
_ROW_LEVEL_MODES = {
    "copy-on-write": "'format-version' = '2'",
    "merge-on-read": (
        "'format-version' = '2', 'write.delete.mode' = 'merge-on-read', "
        "'write.update.mode' = 'merge-on-read', 'write.merge.mode' = 'merge-on-read'"
    ),
    "merge-on-read-v3": (
        "'format-version' = '3', 'write.delete.mode' = 'merge-on-read', "
        "'write.update.mode' = 'merge-on-read', 'write.merge.mode' = 'merge-on-read'"
    ),
}
_ROW_LEVEL_COMMANDS = {
    "merge": """
        MERGE INTO {table} t USING (SELECT 2L AS id, 'b' AS category, 21L AS value) s
        ON t.id = s.id
        WHEN MATCHED THEN UPDATE SET value = s.value
        WHEN NOT MATCHED THEN INSERT *
        """,
    "update": "UPDATE {table} SET value = 31 WHERE id = 3",
    "delete": "DELETE FROM {table} WHERE id = 2",
    # Removes whole data files only, so it commits without a writer.
    "metadata-delete": "DELETE FROM {table} WHERE category = 'a'",
}
_ROW_LEVEL_CASES = [(mode, command) for mode in _ROW_LEVEL_MODES for command in _ROW_LEVEL_COMMANDS]


@contextmanager
def _session_settings(spark, settings):
    for key, value in settings.items():
        spark.conf.set(key, value)
    try:
        yield
    finally:
        for key in settings:
            spark.conf.unset(key)


def _create_table(spark, table, location, mode="copy-on-write"):
    spark.sql(f"DROP TABLE IF EXISTS {table}")
    spark.sql(
        f"""
        CREATE TABLE {table} (id BIGINT, category STRING, value BIGINT)
        USING iceberg
        PARTITIONED BY (category)
        LOCATION '{escape_sql_string_literal(str(location))}'
        TBLPROPERTIES ({_ROW_LEVEL_MODES[mode]})
        """
    )
    spark.sql(
        f"""
        INSERT INTO {table} SELECT /*+ COALESCE(1) */ * FROM VALUES
        (1L, 'a', 10L), (2L, 'b', 20L), (3L, 'b', 30L)
        """
    )


def _snapshot_id(location):
    return _current_snapshot(_find_latest_metadata(location))["snapshot-id"]


def _metadata_files(location):
    return sorted((location / "metadata").glob("*.metadata.json"))


def _rows(spark, table):
    return [tuple(row) for row in spark.table(table).orderBy("id").collect()]


def test_writes_commit_on_the_expected_snapshot(spark, tmp_path):
    table = "expected_snapshot_writes"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        planned = _snapshot_id(location)
        (
            spark.createDataFrame([(4, "c", 40)], _SCHEMA)
            .writeTo(table)
            .option("expected-snapshot-id", str(planned))
            .option("snapshot-property.run-id", "append")
            .append()
        )
        appended = _current_snapshot(_find_latest_metadata(location))
        assert appended["parent-snapshot-id"] == planned
        assert appended["summary"]["run-id"] == "append"

        (
            spark.createDataFrame([(5, "a", 50)], _SCHEMA)
            .writeTo(table)
            .option("expected-snapshot-id", str(appended["snapshot-id"]))
            .overwrite(F.col("category") == "a")
        )
        assert _current_snapshot(_find_latest_metadata(location))["parent-snapshot-id"] == appended["snapshot-id"]
        assert _rows(spark, table) == [(2, "b", 20), (3, "b", 30), (4, "c", 40), (5, "a", 50)]
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize("operation", ["append", "predicate", "dynamic", "overwrite"])
def test_a_write_planned_on_another_snapshot_is_refused_and_changes_nothing(spark, tmp_path, operation):
    table = "expected_snapshot_stale_write"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        stale = _snapshot_id(location)
        spark.sql(f"INSERT INTO {table} VALUES (4L, 'c', 40L)")
        current = _snapshot_id(location)
        rows = _rows(spark, table)
        metadata = _metadata_files(location)

        writer = (
            spark.createDataFrame([(5, "a", 50)], _SCHEMA).writeTo(table).option("expected-snapshot-id", str(stale))
        )
        stale_fence = rf"Iceberg expected snapshot {stale} does not match current snapshot {current}"
        with pytest.raises(AnalysisException, match=stale_fence):
            if operation == "append":
                writer.append()
            elif operation == "predicate":
                writer.overwrite(F.col("category") == "a")
            elif operation == "dynamic":
                writer.overwritePartitions()
            else:
                writer.overwrite(F.lit(True))

        assert _metadata_files(location) == metadata
        assert _rows(spark, table) == rows
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


def test_a_commit_landing_after_the_write_planned_fails_the_write_at_commit(spark, tmp_path):
    table = "expected_snapshot_race"
    location = tmp_path / table
    started = tmp_path / "started"
    released = tmp_path / "released"
    _create_table(spark, table, location)

    @F.udf("long", useArrow=False)
    def wait_for_release(value):
        started.touch()
        deadline = monotonic() + 30
        while not released.exists():
            if monotonic() > deadline:
                msg = "timed out waiting for the competing commit"
                raise TimeoutError(msg)
            sleep(0.01)
        return value

    try:
        planned = _snapshot_id(location)
        # The UDF reads a column, so the write plans first and holds while it runs.
        rows = spark.createDataFrame([(4, "c", 40)], _SCHEMA).select(
            wait_for_release("id").alias("id"), "category", "value"
        )

        def fenced_append():
            rows.writeTo(table).option("expected-snapshot-id", str(planned)).append()

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(fenced_append)
            try:
                deadline = monotonic() + 30
                while not started.exists():
                    if future.done():
                        future.result()
                        pytest.fail("the write completed without running its UDF")
                    assert monotonic() < deadline, "timed out waiting for the write to start"
                    sleep(0.01)
                spark.sql(f"INSERT INTO {table} VALUES (5L, 'c', 50L)")
                current = _snapshot_id(location)
            finally:
                released.touch()
            stale_fence = (
                rf"Iceberg commit failed: reference 'main' "
                rf"expected snapshot Some\({planned}\) but found Some\({current}\)"
            )
            with pytest.raises(AnalysisException, match=stale_fence):
                future.result(timeout=30)

        assert _snapshot_id(location) == current
        assert _rows(spark, table) == [(1, "a", 10), (2, "b", 20), (3, "b", 30), (5, "c", 50)]
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize("value", ["0", "-1", "not-a-snapshot", ""])
def test_an_expected_snapshot_id_that_is_not_a_positive_integer_is_refused(spark, tmp_path, value):
    table = "expected_snapshot_invalid"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        metadata = _metadata_files(location)
        with pytest.raises(Exception, match="expected-snapshot-id"):
            writer = spark.createDataFrame([(4, "c", 40)], _SCHEMA).writeTo(table)
            writer.option("expected-snapshot-id", value).append()
        assert _metadata_files(location) == metadata
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize("entry", ["path", "table"])
@pytest.mark.parametrize("mode", ["ignore", "error"])
def test_an_expected_snapshot_is_refused_for_a_write_that_skips_its_commit(spark, tmp_path, entry, mode):
    table = "expected_snapshot_skipped_commit"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        planned = _snapshot_id(location)
        metadata = _metadata_files(location)
        writer = (
            spark.createDataFrame([(4, "c", 40)], _SCHEMA)
            .write.format("iceberg")
            .mode(mode)
            .option("expected-snapshot-id", str(planned))
        )
        with pytest.raises(Exception, match="ErrorIfExists or IgnoreIfExists"):
            if entry == "path":
                writer.save(str(location))
            else:
                writer.saveAsTable(table)
        assert _metadata_files(location) == metadata
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize(("mode", "command"), _ROW_LEVEL_CASES)
def test_a_row_level_command_commits_on_the_session_expected_snapshot(spark, tmp_path, mode, command):
    table = "expected_snapshot_row_level"
    location = tmp_path / table
    _create_table(spark, table, location, mode)
    try:
        planned = _snapshot_id(location)
        with _session_settings(spark, {_SESSION_EXPECTED_SNAPSHOT: str(planned), _SESSION_RUN_ID: "fenced"}):
            spark.sql(_ROW_LEVEL_COMMANDS[command].format(table=table))
        committed = _current_snapshot(_find_latest_metadata(location))
        assert committed["parent-snapshot-id"] == planned
        assert committed["summary"]["run-id"] == "fenced"
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize(("mode", "command"), _ROW_LEVEL_CASES)
def test_a_row_level_command_planned_on_another_snapshot_is_refused(spark, tmp_path, mode, command):
    table = "expected_snapshot_row_level_stale"
    location = tmp_path / table
    _create_table(spark, table, location, mode)
    try:
        stale = _snapshot_id(location)
        spark.sql(f"INSERT INTO {table} VALUES (4L, 'c', 40L)")
        current = _snapshot_id(location)
        rows = _rows(spark, table)
        metadata = _metadata_files(location)

        stale_fence = rf"Iceberg expected snapshot {stale} does not match current snapshot {current}"
        with (
            _session_settings(spark, {_SESSION_EXPECTED_SNAPSHOT: str(stale)}),
            pytest.raises(AnalysisException, match=stale_fence),
        ):
            spark.sql(_ROW_LEVEL_COMMANDS[command].format(table=table))

        assert _metadata_files(location) == metadata
        assert _rows(spark, table) == rows
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


def test_the_write_option_takes_precedence_over_the_session_expected_snapshot(spark, tmp_path):
    table = "expected_snapshot_precedence"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        stale = _snapshot_id(location)
        spark.sql(f"INSERT INTO {table} VALUES (4L, 'c', 40L)")
        current = _snapshot_id(location)
        with _session_settings(spark, {_SESSION_EXPECTED_SNAPSHOT: str(stale)}):
            (
                spark.createDataFrame([(5, "c", 50)], _SCHEMA)
                .writeTo(table)
                .option("expected-snapshot-id", str(current))
                .append()
            )
        assert _current_snapshot(_find_latest_metadata(location))["parent-snapshot-id"] == current
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


_SESSION_PUBLISH_EMPTY = "spark.sail.iceberg.publish-empty-snapshot"
_NO_OP_COMMANDS = {
    "merge": """
        MERGE INTO {table} t USING (SELECT 99L AS id, 'z' AS category, 0L AS value) s
        ON t.id = s.id
        WHEN MATCHED THEN UPDATE SET value = s.value
        """,
    "update": "UPDATE {table} SET value = 0 WHERE id = 99",
    "delete": "DELETE FROM {table} WHERE id = 99",
    "metadata-delete": "DELETE FROM {table} WHERE category = 'z'",
}
# An insert-only MERGE commits as an append, so it needs the same rule as the commands above.
_FENCED_NO_OP_COMMANDS = {
    **_NO_OP_COMMANDS,
    "insert-only-merge": """
        MERGE INTO {table} t USING (SELECT 1L AS id, 'a' AS category, 10L AS value) s
        ON t.id = s.id
        WHEN NOT MATCHED THEN INSERT *
        """,
}
_NO_OP_CASES = [(mode, command) for mode in _ROW_LEVEL_MODES for command in _FENCED_NO_OP_COMMANDS]


def _assert_empty_append(location, parent, run_id):
    committed = _current_snapshot(_find_latest_metadata(location))
    assert committed["parent-snapshot-id"] == parent
    summary = committed["summary"]
    assert summary["operation"] == "append"
    assert summary.get("run-id") == run_id
    for key in ("added-data-files", "deleted-data-files", "replace-partitions"):
        assert key not in summary


@pytest.mark.parametrize("opted_in", [False, True], ids=["refused", "opted-in"])
@pytest.mark.parametrize(("mode", "command"), _NO_OP_CASES)
def test_a_fenced_row_level_command_that_changes_nothing_publishes_only_when_opted_in(
    spark, tmp_path, mode, command, opted_in
):
    table = "expected_snapshot_row_level_no_op"
    location = tmp_path / table
    _create_table(spark, table, location, mode)
    try:
        planned = _snapshot_id(location)
        rows = _rows(spark, table)
        metadata = _metadata_files(location)
        settings = {_SESSION_EXPECTED_SNAPSHOT: str(planned), _SESSION_RUN_ID: "no-op"}
        statement = _FENCED_NO_OP_COMMANDS[command].format(table=table)

        if opted_in:
            with _session_settings(spark, {**settings, _SESSION_PUBLISH_EMPTY: "true"}):
                spark.sql(statement)
            _assert_empty_append(location, planned, "no-op")
        else:
            with _session_settings(spark, settings), pytest.raises(Exception, match="changes no data"):
                spark.sql(statement)
            assert _metadata_files(location) == metadata
        assert _rows(spark, table) == rows
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize("command", list(_NO_OP_COMMANDS))
def test_an_unfenced_row_level_command_that_changes_nothing_publishes_as_before(spark, tmp_path, command):
    table = "expected_snapshot_row_level_unfenced_no_op"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        planned = _snapshot_id(location)
        with _session_settings(spark, {_SESSION_RUN_ID: "unfenced"}):
            spark.sql(_NO_OP_COMMANDS[command].format(table=table))
        committed = _current_snapshot(_find_latest_metadata(location))
        assert committed["parent-snapshot-id"] == planned
        assert committed["summary"]["operation"] != "append"
        assert committed["summary"]["run-id"] == "unfenced"
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


def test_an_unfenced_delete_that_matches_nothing_keeps_its_delete_snapshot_when_publish_empty_is_set(spark, tmp_path):
    table = "expected_snapshot_unfenced_publish_empty_delete"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        planned = _snapshot_id(location)
        # File statistics exclude every file, so the DELETE commits without a writer.
        with _session_settings(spark, {_SESSION_PUBLISH_EMPTY: "true", _SESSION_RUN_ID: "unfenced"}):
            spark.sql(_NO_OP_COMMANDS["metadata-delete"].format(table=table))
        committed = _current_snapshot(_find_latest_metadata(location))
        assert committed["parent-snapshot-id"] == planned
        summary = committed["summary"]
        assert summary["operation"] == "delete"
        assert summary["deleted-data-files"] == "0"
        assert summary["run-id"] == "unfenced"
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize("opted_in", [False, True], ids=["refused", "opted-in"])
def test_a_fenced_dynamic_overwrite_that_changes_nothing_publishes_only_when_opted_in(spark, tmp_path, opted_in):
    table = "expected_snapshot_dynamic_no_op"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        planned = _snapshot_id(location)
        metadata = _metadata_files(location)
        writer = (
            spark.createDataFrame([(0, "z", 0)], _SCHEMA)
            .limit(0)
            .writeTo(table)
            .option("snapshot-property.run-id", "no-op")
            .option("expected-snapshot-id", str(planned))
        )
        if opted_in:
            writer.option("publish-empty-snapshot", "true").overwritePartitions()
            _assert_empty_append(location, planned, "no-op")
        else:
            with pytest.raises(Exception, match="changes no data"):
                writer.overwritePartitions()
            assert _metadata_files(location) == metadata
        assert _rows(spark, table) == [(1, "a", 10), (2, "b", 20), (3, "b", 30)]
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


def test_a_fenced_empty_append_still_commits_without_opting_in(spark, tmp_path):
    table = "expected_snapshot_empty_append"
    location = tmp_path / table
    _create_table(spark, table, location)
    try:
        planned = _snapshot_id(location)
        (
            spark.createDataFrame([(0, "z", 0)], _SCHEMA)
            .limit(0)
            .writeTo(table)
            .option("snapshot-property.run-id", "no-op")
            .option("expected-snapshot-id", str(planned))
            .append()
        )
        _assert_empty_append(location, planned, "no-op")
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize("command", ["merge", "delete"])
def test_a_fenced_row_level_command_on_a_wap_branch_it_would_create_is_refused_at_planning(spark, tmp_path, command):
    table = "expected_snapshot_new_wap_branch"
    location = tmp_path / table
    spark.sql(
        f"""
        CREATE TABLE {table} (id BIGINT, category STRING, value BIGINT)
        USING iceberg
        PARTITIONED BY (category)
        LOCATION '{escape_sql_string_literal(str(location))}'
        TBLPROPERTIES ('format-version' = '2', 'write.wap.enabled' = 'true')
        """
    )
    try:
        spark.sql(f"INSERT INTO {table} VALUES (1L, 'a', 10L), (2L, 'b', 20L), (3L, 'b', 30L)")
        planned = _snapshot_id(location)
        metadata = _metadata_files(location)
        data_files = sorted(location.rglob("*.parquet"))
        settings = {"spark.wap.branch": "audit", _SESSION_EXPECTED_SNAPSHOT: str(planned)}

        with (
            _session_settings(spark, settings),
            pytest.raises(
                AnalysisException, match=rf"expected snapshot {planned} does not match current snapshot none"
            ),
        ):
            spark.sql(_ROW_LEVEL_COMMANDS[command].format(table=table))

        assert _metadata_files(location) == metadata
        assert sorted(location.rglob("*.parquet")) == data_files
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")
