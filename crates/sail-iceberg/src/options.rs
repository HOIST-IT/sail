// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use datafusion::catalog::Session;
use datafusion::prelude::SessionConfig;
use sail_common_datafusion::datasource::OptionLayer;
use sail_common_datafusion::session::config::SessionConfigService;
pub(crate) use sail_data_source::options::{
    BuildPartialOptions, PartialOptions, ResolveOptions, parsers,
};

use crate::error::{DataSourceError, DataSourceResult};
use crate::spec::snapshots::summary::validate_snapshot_properties;

const SNAPSHOT_PROPERTY_PREFIX: &str = "snapshot-property.";
/// Iceberg's Spark runtime reads this prefix as `SparkSQLProperties.SNAPSHOT_PROPERTY_PREFIX`.
const SESSION_SNAPSHOT_PROPERTY_PREFIX: &str = "spark.sql.iceberg.snapshot-property.";
/// The session setting behind the `expected-snapshot-id` write option. A row-level command
/// takes no write options, so this is how it gets one.
pub(crate) const SESSION_EXPECTED_SNAPSHOT_ID: &str = "spark.sail.iceberg.expected-snapshot-id";
/// The session setting behind the `publish-empty-snapshot` write option.
pub(crate) const SESSION_PUBLISH_EMPTY_SNAPSHOT: &str = "spark.sail.iceberg.publish-empty-snapshot";

/// Parses a snapshot ID that a write must find current: a positive decimal integer.
pub(crate) fn parse_expected_snapshot_id(key: &str, value: &str) -> DataSourceResult<Option<i64>> {
    value
        .bytes()
        .all(|byte| byte.is_ascii_digit())
        .then(|| value.parse::<i64>().ok())
        .flatten()
        .filter(|snapshot_id| *snapshot_id > 0)
        .map(Some)
        .ok_or_else(|| DataSourceError::InvalidOption {
            key: key.to_string(),
            value: value.to_string(),
            cause: Some("an expected snapshot ID must be a positive integer".to_string()),
        })
}

/// Like [`parse_expected_snapshot_id`], but an empty value means no expectation.
pub(crate) fn parse_optional_expected_snapshot_id(
    key: &str,
    value: &str,
) -> DataSourceResult<Option<i64>> {
    if value.is_empty() {
        Ok(None)
    } else {
        parse_expected_snapshot_id(key, value)
    }
}

/// The commit controls set for the session: the expected snapshot ID and whether a commit
/// that changes no data publishes an empty snapshot. An empty value counts as unset.
fn session_commit_controls(config: &SessionConfig) -> DataSourceResult<(Option<i64>, bool)> {
    let Some(service) = config.get_extension::<SessionConfigService>() else {
        return Ok((None, false));
    };
    // The service returns exactly one value per key.
    let mut values = service
        .get_options(&[SESSION_EXPECTED_SNAPSHOT_ID, SESSION_PUBLISH_EMPTY_SNAPSHOT])?
        .into_iter();
    let (expected_snapshot_id, publish_empty_snapshot) =
        (values.next().flatten(), values.next().flatten());
    let expected_snapshot_id = match expected_snapshot_id.as_deref() {
        Some(value) => parse_optional_expected_snapshot_id(SESSION_EXPECTED_SNAPSHOT_ID, value)?,
        None => None,
    };
    let publish_empty_snapshot = match publish_empty_snapshot.as_deref() {
        Some(value) if !value.is_empty() => {
            parsers::parse_bool(SESSION_PUBLISH_EMPTY_SNAPSHOT, value)?
        }
        _ => false,
    };
    Ok((expected_snapshot_id, publish_empty_snapshot))
}

fn is_snapshot_property_option(key: &str) -> bool {
    key.get(..SNAPSHOT_PROPERTY_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(SNAPSHOT_PROPERTY_PREFIX))
}

/// Only operation options may annotate a snapshot; persisted table properties never do.
pub(crate) fn snapshot_properties_from_options(
    options: &[OptionLayer],
) -> DataSourceResult<BTreeMap<String, String>> {
    let mut properties = BTreeMap::new();
    for layer in options {
        if let OptionLayer::OptionList { items } = layer {
            for (key, value) in items {
                if is_snapshot_property_option(key) {
                    // Spark's CaseInsensitiveStringMap exposes lowercased option keys.
                    let suffix = key[SNAPSHOT_PROPERTY_PREFIX.len()..].to_lowercase();
                    properties.insert(suffix, value.clone());
                }
            }
        }
    }
    validate_snapshot_properties(&properties).map_err(|cause| DataSourceError::InvalidOption {
        key: SNAPSHOT_PROPERTY_PREFIX.to_string(),
        value: String::new(),
        cause: Some(cause),
    })?;
    Ok(properties)
}

/// Snapshot properties set for the session, with the keys lowercased like the write options.
pub(crate) fn session_snapshot_properties(
    config: &SessionConfig,
) -> DataSourceResult<BTreeMap<String, String>> {
    let options = match config.get_extension::<SessionConfigService>() {
        Some(service) => service.get_options_with_prefix(SESSION_SNAPSHOT_PROPERTY_PREFIX)?,
        None => BTreeMap::new(),
    };
    let properties = options
        .into_iter()
        .filter_map(|(key, value)| {
            let suffix = key.strip_prefix(SESSION_SNAPSHOT_PROPERTY_PREFIX)?;
            Some((suffix.to_lowercase(), value))
        })
        .collect();
    validate_snapshot_properties(&properties).map_err(|cause| DataSourceError::InvalidOption {
        key: SESSION_SNAPSHOT_PROPERTY_PREFIX.to_string(),
        value: String::new(),
        cause: Some(cause),
    })?;
    Ok(properties)
}

pub mod r#gen {
    include!(concat!(env!("OUT_DIR"), "/options/iceberg.rs"));
}

impl r#gen::IcebergReadOptions {
    pub(crate) fn resolve_option_layers(options: Vec<OptionLayer>) -> DataSourceResult<Self> {
        validate_snapshot_selectors(&options)?;
        let mut partial = r#gen::IcebergReadPartialOptions::initialize();
        for layer in options {
            partial.merge(layer.build_partial_options()?);
        }
        partial.finalize()
    }
}

impl ResolveOptions for r#gen::IcebergReadOptions {
    fn resolve(_ctx: &dyn Session, options: Vec<OptionLayer>) -> DataSourceResult<Self> {
        Self::resolve_option_layers(options)
    }
}

// Validate before merging so that contradictory aliases cannot overwrite one another.
fn validate_snapshot_selectors(options: &[OptionLayer]) -> DataSourceResult<()> {
    let mut selected: Option<(&str, &str)> = None;
    for layer in options {
        let OptionLayer::OptionList { items } = layer else {
            continue;
        };
        for (key, value) in items {
            let selector = match key.to_ascii_lowercase().as_str() {
                "versionasof" | "version_as_of" => "versionAsOf",
                "snapshotid" | "snapshot_id" | "snapshot-id" => "snapshotId",
                "timestampasof" | "timestamp_as_of" => "timestampAsOf",
                "ref" | "use_ref" | "iceberg.ref" => "ref",
                "branch" => "branch",
                "tag" => "tag",
                _ => continue,
            };
            if value.trim().is_empty() {
                return Err(DataSourceError::InvalidOption {
                    key: key.clone(),
                    value: value.clone(),
                    cause: Some("Iceberg snapshot selector must not be empty".to_string()),
                });
            }
            if let Some((previous, previous_value)) = selected
                && (previous != selector || previous_value != value)
            {
                return Err(DataSourceError::InvalidOption {
                    key: key.clone(),
                    value: value.clone(),
                    cause: Some(format!(
                        "Conflicting Iceberg snapshot selectors: {previous} and {key}. \
                         Specify only one selector, with identical values for aliases"
                    )),
                });
            }
            selected = Some((selector, value));
        }
    }
    Ok(())
}

impl ResolveOptions for r#gen::IcebergWriteOptions {
    fn resolve(ctx: &dyn Session, options: Vec<OptionLayer>) -> DataSourceResult<Self> {
        let mut partial = r#gen::IcebergWritePartialOptions::initialize();
        // A write option takes precedence over the session property with the same key.
        let mut snapshot_properties = session_snapshot_properties(ctx.config())?;
        snapshot_properties.extend(snapshot_properties_from_options(&options)?);
        partial.snapshot_properties = Some(snapshot_properties);
        // Like the snapshot properties, the session commit controls are the lowest layer.
        let (expected_snapshot_id, publish_empty_snapshot) = session_commit_controls(ctx.config())?;
        partial.caller_expected_snapshot_id = Some(expected_snapshot_id);
        partial.publish_empty_snapshot = Some(publish_empty_snapshot);
        let mut selected_branch: Option<String> = None;
        for layer in options {
            if let OptionLayer::OptionList { items } = &layer {
                for (key, value) in items {
                    if key.eq_ignore_ascii_case("wap-id") {
                        return Err(crate::error::DataSourceError::InvalidOption {
                            key: key.clone(),
                            value: value.clone(),
                            cause: Some(
                                "Iceberg 'wap-id' write option is not supported; use session config 'spark.wap.id' instead"
                                    .to_string(),
                            ),
                        });
                    }
                    if key.eq_ignore_ascii_case("branch") {
                        if value.trim().is_empty() {
                            return Err(crate::error::DataSourceError::InvalidOption {
                                key: key.clone(),
                                value: value.clone(),
                                cause: Some("Iceberg branch name must not be empty".to_string()),
                            });
                        }
                        if let Some(previous) = &selected_branch
                            && previous != value
                        {
                            return Err(crate::error::DataSourceError::InvalidOption {
                                key: key.clone(),
                                value: value.clone(),
                                cause: Some(format!(
                                    "Explicitly configured branch [{value}] and write option [{previous}] are in conflict"
                                )),
                            });
                        }
                        selected_branch = Some(value.clone());
                    }
                }
            }
            partial.merge(layer.build_partial_options()?);
        }
        partial.finalize()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::execution::context::SessionContext;
    use datafusion::execution::{SessionState, SessionStateBuilder};
    use datafusion_common::DataFusionError;
    use sail_common_datafusion::session::config::SessionConfigProvider;

    use super::*;
    use crate::spec::snapshots::summary::RESERVED_SNAPSHOT_PROPERTIES;

    struct Provider {
        options: BTreeMap<String, String>,
        fail: bool,
    }

    impl SessionConfigProvider for Provider {
        fn get_options(&self, keys: &[&str]) -> datafusion_common::Result<Vec<Option<String>>> {
            Ok(keys
                .iter()
                .map(|key| self.options.get(*key).cloned())
                .collect())
        }

        fn get_options_with_prefix(
            &self,
            prefix: &str,
        ) -> datafusion_common::Result<BTreeMap<String, String>> {
            assert_eq!(prefix, SESSION_SNAPSHOT_PROPERTY_PREFIX);
            if self.fail {
                return Err(DataFusionError::Plan("provider failed".to_string()));
            }
            Ok(self.options.clone())
        }
    }

    fn state(properties: &[(&str, &str)], fail: bool) -> SessionState {
        let options = properties
            .iter()
            .map(|(key, value)| {
                (
                    format!("{SESSION_SNAPSHOT_PROPERTY_PREFIX}{key}"),
                    value.to_string(),
                )
            })
            .collect();
        let service = SessionConfigService::new(Arc::new(Provider { options, fail }));
        SessionStateBuilder::new()
            .with_config(SessionConfig::new().with_extension(Arc::new(service)))
            .build()
    }

    fn settings_state(settings: &[(&str, &str)]) -> SessionState {
        let options = settings
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        let service = SessionConfigService::new(Arc::new(Provider {
            options,
            fail: false,
        }));
        SessionStateBuilder::new()
            .with_config(SessionConfig::new().with_extension(Arc::new(service)))
            .build()
    }

    fn resolve_expected_snapshot_id(
        settings: &[(&str, &str)],
        option: Option<&str>,
    ) -> DataSourceResult<Option<i64>> {
        let items = option
            .map(|value| vec![("Expected-Snapshot-Id".to_string(), value.to_string())])
            .unwrap_or_default();
        r#gen::IcebergWriteOptions::resolve(
            &settings_state(settings),
            vec![OptionLayer::OptionList { items }],
        )
        .map(|options| options.caller_expected_snapshot_id)
    }

    #[test]
    fn expected_snapshot_id_write_option_overrides_the_session() -> DataSourceResult<()> {
        let session = [(SESSION_EXPECTED_SNAPSHOT_ID, "7")];
        assert_eq!(resolve_expected_snapshot_id(&[], None)?, None);
        assert_eq!(resolve_expected_snapshot_id(&[], Some("9"))?, Some(9));
        assert_eq!(resolve_expected_snapshot_id(&session, None)?, Some(7));
        assert_eq!(resolve_expected_snapshot_id(&session, Some("9"))?, Some(9));
        // An empty session value counts as unset, like an unset key.
        let empty = [(SESSION_EXPECTED_SNAPSHOT_ID, "")];
        assert_eq!(resolve_expected_snapshot_id(&empty, None)?, None);
        Ok(())
    }

    #[test]
    fn expected_snapshot_id_must_be_a_positive_integer() {
        for value in ["", "0", "-1", "+1", " 1", "1.0", "x", "9223372036854775808"] {
            let result = resolve_expected_snapshot_id(&[], Some(value));
            assert!(
                matches!(&result, Err(DataSourceError::InvalidOption { key, .. })
                    if key == "Expected-Snapshot-Id"),
                "{value:?}: {result:?}"
            );
        }
        for value in ["0", "-1", " 1", "x"] {
            let result =
                resolve_expected_snapshot_id(&[(SESSION_EXPECTED_SNAPSHOT_ID, value)], None);
            assert!(
                matches!(&result, Err(DataSourceError::InvalidOption { key, .. })
                    if key == SESSION_EXPECTED_SNAPSHOT_ID),
                "{value:?}: {result:?}"
            );
        }
    }

    #[test]
    fn publish_empty_snapshot_write_option_overrides_the_session() -> DataSourceResult<()> {
        let resolve = |settings: &[(&str, &str)], option: Option<&str>| {
            let items = option
                .map(|value| vec![("Publish-Empty-Snapshot".to_string(), value.to_string())])
                .unwrap_or_default();
            r#gen::IcebergWriteOptions::resolve(
                &settings_state(settings),
                vec![OptionLayer::OptionList { items }],
            )
            .map(|options| options.publish_empty_snapshot)
        };
        let session = [(SESSION_PUBLISH_EMPTY_SNAPSHOT, "true")];
        assert!(!resolve(&[], None)?);
        assert!(resolve(&[], Some("true"))?);
        assert!(resolve(&session, None)?);
        assert!(!resolve(&session, Some("false"))?);
        assert!(!resolve(&[(SESSION_PUBLISH_EMPTY_SNAPSHOT, "")], None)?);
        assert!(matches!(
            resolve(&[], Some("maybe")),
            Err(DataSourceError::InvalidOption { .. })
        ));
        assert!(matches!(
            resolve(&[(SESSION_PUBLISH_EMPTY_SNAPSHOT, "maybe")], None),
            Err(DataSourceError::InvalidOption { .. })
        ));
        Ok(())
    }

    #[test]
    fn session_snapshot_properties_are_the_lowest_option_layer() -> DataSourceResult<()> {
        let state = state(&[("Run-ID", "session"), ("job", "session-job")], false);
        let resolve = |items: Vec<(String, String)>| {
            r#gen::IcebergWriteOptions::resolve(&state, vec![OptionLayer::OptionList { items }])
                .map(|options| options.snapshot_properties)
        };
        assert_eq!(
            resolve(vec![])?,
            BTreeMap::from([
                ("run-id".into(), "session".into()),
                ("job".into(), "session-job".into()),
            ])
        );
        assert_eq!(
            resolve(vec![("snapshot-property.RUN-ID".into(), "write".into())])?,
            BTreeMap::from([
                ("run-id".into(), "write".into()),
                ("job".into(), "session-job".into()),
            ])
        );
        Ok(())
    }

    #[test]
    fn session_snapshot_properties_reject_engine_keys_and_provider_errors() {
        for suffix in ["Operation", ""] {
            let result =
                r#gen::IcebergWriteOptions::resolve(&state(&[(suffix, "x")], false), vec![]);
            assert!(
                matches!(
                    &result,
                    Err(DataSourceError::InvalidOption { key, .. })
                        if key == SESSION_SNAPSHOT_PROPERTY_PREFIX
                ),
                "{suffix}"
            );
        }
        let result = r#gen::IcebergWriteOptions::resolve(&state(&[], true), vec![]);
        assert!(matches!(
            result.map_err(DataFusionError::from),
            Err(DataFusionError::Plan(message)) if message == "provider failed"
        ));
    }

    #[test]
    fn snapshot_properties_are_case_insensitive_operation_options_only() -> DataSourceResult<()> {
        let layers = vec![
            OptionLayer::OptionList {
                items: vec![
                    ("snapshot-property.Run.ID".into(), "First".into()),
                    ("snapshot-property.empty".into(), "".into()),
                    (
                        "snapshot-property.snapshot-property.inner".into(),
                        " Once ".into(),
                    ),
                    ("snapshot-property.added-custom".into(), "Allowed".into()),
                    ("snapshot-property.total-custom".into(), "Allowed".into()),
                    ("snapshot-property".into(), "not-a-prefix".into()),
                ],
            },
            OptionLayer::TablePropertyList {
                items: vec![
                    ("snapshot-property.table-only".into(), "ignored".into()),
                    ("option.snapshot-property.run.id".into(), "ignored".into()),
                    ("snapshot-property.operation".into(), "ignored".into()),
                ],
            },
            OptionLayer::OptionList {
                items: vec![("SNAPSHOT-PROPERTY.RUN.ID".into(), "CaseValue".into())],
            },
        ];
        let ctx = SessionContext::new();
        let options = r#gen::IcebergWriteOptions::resolve(&ctx.state(), layers)?;
        assert_eq!(
            options.snapshot_properties,
            BTreeMap::from([
                ("run.id".into(), "CaseValue".into()),
                ("empty".into(), "".into()),
                ("snapshot-property.inner".into(), " Once ".into()),
                ("added-custom".into(), "Allowed".into()),
                ("total-custom".into(), "Allowed".into()),
            ])
        );
        assert!(
            r#gen::IcebergWriteOptions::resolve(&ctx.state(), vec![])?
                .snapshot_properties
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn snapshot_properties_reject_all_engine_keys_and_empty_suffix() {
        for suffix in RESERVED_SNAPSHOT_PROPERTIES.into_iter().chain([""]) {
            for suffix in [suffix.to_string(), suffix.to_uppercase()] {
                let result = snapshot_properties_from_options(&[OptionLayer::OptionList {
                    items: vec![(format!("snapshot-property.{suffix}"), "override".into())],
                }]);
                assert!(
                    matches!(result, Err(DataSourceError::InvalidOption { .. })),
                    "{suffix}"
                );
            }
        }
    }
}
