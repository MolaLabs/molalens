//! Streaming summaries for the measured records, independent of the input format.
//! ```
//! let mut summary = lens_reader::dataset::Summary::default();
//! summary.add(&["fish".into()], "test", &[], &Default::default(), true, Some([64,48,3])).unwrap();
//! assert_eq!(summary.take_classes()[0]["images"], 1);
//! ```
use crate::{metrics::percentile, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

type Counts = BTreeMap<String, u64>;
const CLASS_WINDOW: usize = 256;

pub fn role(name: &str) -> &'static str {
    match name.to_lowercase().as_str() {
        "id" | "sample_id" => "id",
        "label" | "target" | "class" | "fraud" | "is_fraud" | "isfraud" => "label",
        "split" | "partition" => "split",
        "text" => "text",
        "messages" | "conversations" => "chat",
        _ => "feature",
    }
}

/// Infer ImageFolder roles from the path inside the selected source.
pub fn image_roles(path: &str) -> (Option<&str>, Option<&str>) {
    let Some((parent, _)) = path.rsplit_once('/') else {
        return (None, None);
    };
    let split = parent.split('/').find(|v| {
        matches!(
            v.to_ascii_lowercase().as_str(),
            "train" | "test" | "val" | "valid" | "validation" | "training" | "testing"
        )
    });
    let label = parent.rsplit('/').next().filter(|v| {
        Some(*v) != split && !matches!(v.to_ascii_lowercase().as_str(), "" | "images" | "photos")
    });
    (split, label)
}

#[derive(Default)]
struct Class {
    splits: Counts,
    instances: u64,
}

#[derive(Default)]
pub struct Summary {
    rows: u64,
    hashed: u64,
    classes: BTreeMap<String, Class>,
    splits: Counts,
    dimensions: BTreeMap<[u32; 3], (u64, u64)>,
    issues: Counts,
    groups: usize,
    key_bytes: usize,
}

#[derive(Deserialize)]
struct Context {
    total: Option<u64>,
    seed: u64,
    format: String,
    image: bool,
    text: bool,
    chat: bool,
    orphans: u64,
    duplicates: BTreeMap<String, (u64, u64)>,
}

fn check(name: &str, count: u64, groups: Option<u64>, coverage: &Value, available: bool) -> Value {
    let complete = coverage["complete"] == true && available;
    let known = count > 0 || complete;
    let status = match (count, complete, name) {
        (0, true, _) => "pass",
        (0, false, _) => "unknown",
        (_, _, "long text" | "duplicate") => "warning",
        _ => "fail",
    };
    let message = if known {
        let detail = groups
            .map(|n| format!(" in {n} groups"))
            .unwrap_or_default();
        format!("{count} affected{detail}")
    } else {
        "Not fully checked".to_owned()
    };
    let mut scope = coverage.clone();
    scope["complete"] = json!(complete);
    json!({"name":name, "status":status,"count":known.then_some(count),
        "groups":groups.filter(|_|known),"message":message,"coverage":scope})
}

impl Summary {
    pub fn add(
        &mut self,
        labels: &[String],
        split: &str,
        issues: &[String],
        instances: &Counts,
        hashed: bool,
        dimensions: Option<[u32; 3]>,
    ) -> Result<()> {
        self.rows += 1;
        self.hashed += u64::from(hashed);
        if !split.is_empty() {
            let n = self.splits.entry(split.to_owned()).or_default();
            if *n == 0 {
                self.key_bytes += split.len();
            }
            *n += 1;
            if self.splits.len() > 1024 || self.key_bytes > 32 << 20 {
                return Err("Too many classes or splits");
            }
        }
        let split = if split.is_empty() {
            "unassigned"
        } else {
            split
        };
        for label in labels.iter().collect::<BTreeSet<_>>() {
            let item = self.classes.entry(label.clone()).or_default();
            if item.splits.is_empty() {
                self.key_bytes += label.len();
            }
            item.instances = item
                .instances
                .checked_add(*instances.get(label).unwrap_or(&0))
                .ok_or("Too many instances")?;
            let n = item.splits.entry(split.to_owned()).or_default();
            if *n == 0 {
                self.groups += 1;
                self.key_bytes += split.len();
            }
            *n += 1;
            if self.classes.len() > 100_000 || self.groups > 1_000_000 || self.key_bytes > 32 << 20
            {
                return Err("Too many classes or splits");
            }
        }
        for issue in issues.iter().collect::<BTreeSet<_>>() {
            *self.issues.entry(issue.clone()).or_default() += 1;
        }
        if let Some(size) = dimensions {
            self.dimensions.entry(size).or_insert((0, self.rows)).0 += 1;
        }
        Ok(())
    }

    /// Finalize before draining classes into a separate index.
    pub fn result(&self, context: &str) -> Result<Value> {
        let ctx: Context = serde_json::from_str(context).map_err(|_| "Invalid dataset coverage")?;
        let complete = Some(self.rows) == ctx.total;
        let method = if complete {
            "all records"
        } else if ctx.image {
            "seeded files"
        } else if matches!(ctx.format.as_str(), "parquet" | "pq") {
            "seeded row-group prefixes"
        } else {
            "prefix"
        };
        let sample = json!({"processed":self.rows,"total":ctx.total,"complete":complete,"seed":ctx.seed,"method":method,"unit":"records"});
        let mut counts = self.issues.clone();
        if ctx.image {
            for name in ["missing file", "unreadable image", "invalid annotation"] {
                counts.entry(name.into()).or_default();
            }
        } else {
            counts.entry("empty value".into()).or_default();
        }
        if ctx.text {
            counts.entry("long text".into()).or_default();
            if ctx.chat {
                counts.entry("empty turn".into()).or_default();
            }
        }
        if ctx.orphans > 0 {
            counts.insert("orphan annotation".into(), ctx.orphans);
        }
        let mut checks: Vec<_> = counts
            .iter()
            .map(|(name, &n)| check(name, n, None, &sample, true))
            .collect();
        let mut scope = sample.clone();
        scope["processed"] = json!(self.hashed);
        scope["complete"] = json!(complete && self.hashed == self.rows);
        for name in ["duplicate", "split leakage"] {
            let &(affected, groups) = ctx.duplicates.get(name).ok_or("Missing duplicate counts")?;
            let available = name != "split leakage" || self.splits.len() > 1;
            checks.push(check(name, affected, Some(groups), &scope, available));
        }
        let mut sizes: Vec<_> = self.dimensions.iter().collect();
        sizes.sort_unstable_by_key(|(_, (n, first))| (std::cmp::Reverse(*n), *first));
        let dimensions: Vec<_> = sizes
            .into_iter()
            .take(100)
            .map(|([w, h, c], (n, _))| {
                json!({
                    "width":w,"height":h,"channels":c,"count":n
                })
            })
            .collect();
        Ok(
            json!({"coverage":sample,"checks":checks,"dimensions":dimensions,"splits":self.splits,"class_count":self.classes.len()}),
        )
    }

    pub fn take_classes(&mut self) -> Vec<Value> {
        let mut rows = Vec::new();
        for _ in 0..CLASS_WINDOW {
            let Some((name, class)) = self.classes.pop_first() else {
                break;
            };
            let images = class.splits.values().sum::<u64>();
            rows.push(json!({"name":name,"images":images,"instances":class.instances,"splits":class.splits}));
        }
        rows
    }
}

pub struct Histogram {
    edges: Vec<f64>,
    counts: Vec<u64>,
}

impl Histogram {
    pub fn new(low: f64, high: f64) -> Result<Self> {
        if !low.is_finite() || !high.is_finite() || low > high {
            return Err("Invalid histogram bounds");
        }
        let mut edges = vec![low];
        let step = (high - low) / 20.;
        for i in 1..20 {
            let x = f64::from(i);
            let edge = if step == 0. || !step.is_finite() {
                low * (1. - x / 20.) + high * (x / 20.)
            } else {
                low + x * step
            };
            if edge > *edges.last().unwrap() && edge < high {
                edges.push(edge);
            }
        }
        edges.push(high);
        let counts = vec![0; edges.len() - 1];
        Ok(Self { edges, counts })
    }

    pub fn add(&mut self, value: f64) {
        let end = self.counts.len();
        if self.edges[0] <= value && value <= self.edges[end] {
            let slot = self.edges[1..end].partition_point(|v| *v <= value);
            self.counts[slot] += 1;
        }
    }

    pub fn result(&self) -> Value {
        Value::Array(
            self.edges
                .windows(2)
                .zip(&self.counts)
                .map(|(limits, n)| json!({"low":limits[0],"high":limits[1],"count":n}))
                .collect(),
        )
    }
}

pub fn distribution(sample: &[f64], finite: u64) -> Result<Value> {
    if sample.is_empty()
        || sample.len() > 16384
        || sample.len() as u64 > finite
        || !sample.iter().all(|v| v.is_finite())
    {
        return Err("Invalid dataset reservoir");
    }
    let mut sample = sample.to_vec();
    sample.sort_unstable_by(f64::total_cmp);
    let mut histogram = Histogram::new(sample[0], sample[sample.len() - 1])?;
    for &v in &sample {
        histogram.add(v);
    }
    let mut info = json!({"quantile_sample":sample.len(),"histogram":histogram.result(),
        "histogram_method": if finite>sample.len() as u64 {"sample"}else{"full"}});
    for (name, q) in [
        ("p1", 0.01),
        ("p05", 0.05),
        ("p25", 0.25),
        ("p50", 0.5),
        ("median", 0.5),
        ("p75", 0.75),
        ("p95", 0.95),
        ("p99", 0.99),
    ] {
        info[name] = json!(percentile(&sample, q));
    }
    Ok(info)
}

pub fn classes_json(summary: &mut Summary) -> String {
    Value::Array(summary.take_classes()).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_role_map_for_table_probes_and_inspection() {
        assert_eq!(role("Is_Fraud"), "label");
        assert_eq!(role("Classroom"), "feature");
        assert_eq!(role("Conversations"), "chat");
        assert_eq!(role("PARTITION"), "split");
    }

    fn context(total: Option<u64>) -> String {
        json!({
            "total":total,"seed":42,"format":"imagefolder","image":true,
            "text":false,"chat":false,"orphans":0,
            "duplicates":{"duplicate":[0,0],"split leakage":[0,0]}
        })
        .to_string()
    }

    #[test]
    fn one_issue_per_record_and_no_false_pass_on_incomplete_hashes() {
        let mut summary = Summary::default();
        let repeated = ["invalid annotation".into(), "invalid annotation".into()];
        let labels = ["fish".into(), "fish".into()];
        let counts = BTreeMap::from([("fish".to_owned(), 4)]);
        summary
            .add(&labels, "train", &repeated, &counts, false, Some([8, 3, 3]))
            .unwrap();
        summary
            .add(&[], "test", &[], &Counts::default(), true, Some([2, 4, 1]))
            .unwrap();
        let partial = summary.result(&context(None)).unwrap();
        assert_eq!(partial["checks"][0]["count"], 1);
        assert_eq!(partial["checks"][0]["status"], "fail");
        assert_eq!(partial["checks"][1]["status"], "unknown");
        let all = summary.result(&context(Some(2))).unwrap();
        assert_eq!(all["checks"][1]["status"], "pass");
        assert_eq!(all["checks"][3]["status"], "unknown");
        assert_eq!(all["checks"][4]["coverage"]["processed"], 1);
        assert_eq!(all["dimensions"][0]["width"], 8);
        let rows = summary.take_classes();
        assert_eq!(rows[0]["instances"], 4);
        assert_eq!(rows[0]["images"], 1);
    }

    #[test]
    fn class_windows_are_ordered_and_bounded() {
        let mut summary = Summary::default();
        for i in (0..259).rev() {
            summary
                .add(
                    &[format!("class-{i:03}")],
                    "",
                    &[],
                    &Counts::default(),
                    true,
                    None,
                )
                .unwrap();
        }
        let first = summary.take_classes();
        assert_eq!(first.len(), 256);
        assert_eq!(first[0]["name"], "class-000");
        let last = summary.take_classes();
        assert_eq!(last.len(), 3);
        assert_eq!(last[0]["name"], "class-256");
        assert!(summary.take_classes().is_empty());
    }

    #[test]
    fn bins_are_half_open_except_the_last_and_quantiles_are_interpolated() {
        let report = distribution(&[0., 1., 2., 20.], 100).unwrap();
        assert_eq!(report["median"], 1.5);
        assert_eq!(report["histogram_method"], "sample");
        assert_eq!(report["histogram"][0]["count"], 1);
        assert_eq!(report["histogram"][1]["count"], 1);
        assert_eq!(report["histogram"][19]["count"], 1);
        let constant = distribution(&[5., 5.], 2).unwrap();
        assert_eq!(
            constant["histogram"],
            json!([{"low":5.,"high":5.,"count":2}])
        );
        assert!(distribution(&[f64::INFINITY], 1).is_err());
        assert!(distribution(&[0.; 16385], 16385).is_err());
    }
}
