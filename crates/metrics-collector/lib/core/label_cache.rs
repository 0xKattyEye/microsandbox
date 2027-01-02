//! In-process cache of per-sandbox labels for the metrics read path.
//!
//! On each tick the collector reads the active sandboxes from shared memory and
//! resolves their labels from the catalog config that describes the running VM.
//! The cache avoids reparsing unchanged configs while still refreshing when a
//! sandbox restarts quickly enough to remain in consecutive snapshots.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::Arc,
};

use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

use crate::error::{MetricsCollectorError, MetricsCollectorResult};

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

/// One sandbox's labels as `(key, value)` pairs, ordered by key for stable
/// output.
pub(crate) type LabelSet = Vec<(String, String)>;

/// A parsed label set and the config JSON from which it was derived.
struct CacheEntry {
    config_json: String,
    labels: Arc<LabelSet>,
}

/// Caches each active sandbox's labels, keyed on `sandbox_id`.
///
/// An entry is reparsed when its effective config changes. Presence-based
/// eviction still bounds the cache to the active sandbox count.
#[derive(Default)]
pub(crate) struct LabelCache {
    by_sandbox_id: HashMap<i32, CacheEntry>,
}

//--------------------------------------------------------------------------------------------------
// Methods
//--------------------------------------------------------------------------------------------------

impl LabelCache {
    /// An empty cache.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Drop cached entries for sandboxes absent from the current snapshot.
    pub(crate) fn sync(&mut self, active: &HashSet<i32>) {
        self.by_sandbox_id.retain(|id, _| active.contains(id));
    }

    /// Labels parsed from `config_json`, reusing an unchanged cached entry.
    pub(crate) fn get_or_parse(
        &mut self,
        sandbox_id: i32,
        config_json: &str,
    ) -> MetricsCollectorResult<Arc<LabelSet>> {
        if let Some(entry) = self.by_sandbox_id.get_mut(&sandbox_id) {
            if entry.config_json == config_json {
                return Ok(entry.labels.clone());
            }
            let labels = Arc::new(extract_labels(config_json).map_err(|error| {
                MetricsCollectorError::Custom(format!(
                    "parse active config labels for sandbox id {sandbox_id}: {error}"
                ))
            })?);
            entry.config_json.clear();
            entry.config_json.push_str(config_json);
            entry.labels = labels.clone();
            return Ok(labels);
        }

        let labels = Arc::new(extract_labels(config_json).map_err(|error| {
            MetricsCollectorError::Custom(format!(
                "parse active config labels for sandbox id {sandbox_id}: {error}"
            ))
        })?);
        self.by_sandbox_id.insert(
            sandbox_id,
            CacheEntry {
                config_json: config_json.to_owned(),
                labels: labels.clone(),
            },
        );
        Ok(labels)
    }

    /// Number of cached sandboxes. Test helper for asserting eviction.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.by_sandbox_id.len()
    }
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Streaming zero-DOM JSON extractor that validates the complete config document while skipping
/// every field other than the top-level `"labels"` object via [`IgnoredAny`].
///
/// Semantics match deserializing into `serde_json::Value` and reading `config.get("labels")`:
/// - Invalid JSON or trailing bytes are rejected.
/// - Non-object top-level JSON values yield an empty label set.
/// - When `"labels"` is present on a top-level object, it must be a JSON object whose values are
///   all strings; duplicate keys use last-wins ordering.
fn extract_labels(config_json: &str) -> Result<LabelSet, String> {
    let mut deserializer = serde_json::Deserializer::from_str(config_json);
    let labels = match deserializer.deserialize_any(TopLevelConfigVisitor) {
        Ok(Some(labels)) => labels,
        Ok(None) => LabelSet::new(),
        Err(error) => return Err(format!("invalid JSON: {error}")),
    };
    deserializer
        .end()
        .map_err(|error| format!("invalid JSON: {error}"))?;
    Ok(labels)
}

enum TopKey {
    Labels,
    Other,
}

impl<'de> serde::Deserialize<'de> for TopKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct TopKeyVisitor;
        impl Visitor<'_> for TopKeyVisitor {
            type Value = TopKey;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object key")
            }
            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
                Ok(if value == "labels" {
                    TopKey::Labels
                } else {
                    TopKey::Other
                })
            }
        }
        deserializer.deserialize_str(TopKeyVisitor)
    }
}

struct TopLevelConfigVisitor;

impl<'de> Visitor<'de> for TopLevelConfigVisitor {
    type Value = Option<LabelSet>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut last_labels: Option<Result<LabelSet, &'static str>> = None;
        while let Some(key) = map.next_key::<TopKey>()? {
            match key {
                TopKey::Labels => {
                    last_labels = Some(map.next_value_seed(LabelsFieldSeed)?);
                }
                TopKey::Other => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        match last_labels {
            Some(Ok(set)) => Ok(Some(set)),
            Some(Err(msg)) => Err(de::Error::custom(msg)),
            None => Ok(None),
        }
    }

    fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct LabelsFieldSeed;

impl<'de> DeserializeSeed<'de> for LabelsFieldSeed {
    type Value = Result<LabelSet, &'static str>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(LabelsFieldVisitor)
    }
}

struct LabelsFieldVisitor;

impl<'de> Visitor<'de> for LabelsFieldVisitor {
    type Value = Result<LabelSet, &'static str>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object mapping label keys to string values")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut pairs = LabelSet::new();
        while let Some(key) = map.next_key::<String>()? {
            let value: String = map.next_value()?;
            pairs.push((key, value));
        }
        Ok(Ok(normalize_label_pairs(pairs)))
    }

    fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(Err("labels must be an object"))
    }

    fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(Err("labels must be an object"))
    }

    fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(Err("labels must be an object"))
    }

    fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(Err("labels must be an object"))
    }

    fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(Err("labels must be an object"))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Err("labels must be an object"))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Err("labels must be an object"))
    }
}

/// Sort label pairs by key and coalesce duplicates keeping the last occurrence, matching
/// `BTreeMap::insert` semantics without per-node heap allocation.
fn normalize_label_pairs(mut pairs: LabelSet) -> LabelSet {
    if pairs.len() <= 1 {
        return pairs;
    }
    if pairs.windows(2).all(|w| w[0].0 < w[1].0) {
        return pairs;
    }
    // Stable sort preserves last-wins order for duplicate keys.
    pairs.sort_by(|left, right| left.0.cmp(&right.0));
    let mut write = 0;
    for read in 0..pairs.len() {
        if read + 1 < pairs.len() && pairs[read].0 == pairs[read + 1].0 {
            continue;
        }
        if write != read {
            pairs.swap(write, read);
        }
        write += 1;
    }
    pairs.truncate(write);
    pairs
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_or_parse_sorts_then_caches_labels() {
        let mut cache = LabelCache::new();
        let config = r#"{"labels":{"user.id":"alice","tier":"web"}}"#;

        let first = cache.get_or_parse(1, config).unwrap();
        assert_eq!(
            *first,
            vec![
                ("tier".to_string(), "web".to_string()),
                ("user.id".to_string(), "alice".to_string()),
            ]
        );
        let cached = cache.get_or_parse(1, config).unwrap();

        assert!(Arc::ptr_eq(&first, &cached));
    }

    #[test]
    fn changed_config_refreshes_same_sandbox_id() {
        let mut cache = LabelCache::new();
        let first = cache
            .get_or_parse(1, r#"{"labels":{"user.id":"alice"}}"#)
            .unwrap();
        let refreshed = cache
            .get_or_parse(1, r#"{"labels":{"user.id":"bob"}}"#)
            .unwrap();

        assert!(!Arc::ptr_eq(&first, &refreshed));
        assert_eq!(*refreshed, vec![("user.id".to_string(), "bob".to_string())]);
    }

    #[test]
    fn missing_labels_caches_an_empty_set() {
        let mut cache = LabelCache::new();

        let labels = cache.get_or_parse(1, r#"{"name":"api"}"#).unwrap();

        assert!(labels.is_empty());
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn sync_evicts_absent_sandboxes() {
        let mut cache = LabelCache::new();
        cache.get_or_parse(1, "{}").unwrap();
        cache.get_or_parse(2, "{}").unwrap();

        cache.sync(&HashSet::from([2]));

        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn streaming_parser_matches_serde_json_value_semantics() {
        let mut cache = LabelCache::new();

        // Large nested non-label payloads are skipped without allocating DOM nodes.
        let big = format!(
            r#"{{"mounts":[{{"src":"{}","dst":"/work"}}],"nested":{{"a":[1,2,3,true,null]}},"labels":{{"z":"1","a":"2","z":"3"}}}}"#,
            "x".repeat(4096)
        );
        let parsed = cache.get_or_parse(1, &big).unwrap();
        assert_eq!(
            *parsed,
            vec![
                ("a".to_string(), "2".to_string()),
                ("z".to_string(), "3".to_string()),
            ]
        );

        // Non-object top-level JSON values yield an empty set (matching Value::get).
        for raw in ["null", "[]", "[1,2,3]", "42", "\"hello\"", "true"] {
            assert!(cache.get_or_parse(2, raw).unwrap().is_empty(), "raw={raw}");
        }

        // Non-object `labels` field is rejected.
        for raw in [
            r#"{"labels":null}"#,
            r#"{"labels":[]}"#,
            r#"{"labels":123}"#,
            r#"{"labels":"bad"}"#,
        ] {
            assert!(cache.get_or_parse(3, raw).is_err(), "raw={raw}");
        }

        // Non-string label values, invalid JSON, and trailing tokens are rejected.
        for raw in [
            r#"{"labels":{"k":1}}"#,
            r#"{"labels":{"k":null}}"#,
            r#"{"labels":{"k":"v"}} trailing"#,
            r#"{"unrelated": broken}"#,
        ] {
            assert!(cache.get_or_parse(4, raw).is_err(), "raw={raw}");
        }
    }
}
