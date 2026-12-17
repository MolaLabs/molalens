//! Compare saved interfaces without opening either source.
use super::{json, Result, Value, MAX_BYTES};
use std::collections::BTreeSet;

fn field<'a>(spec: &'a Value, key: &str) -> &'a Value {
    for layer in ["confirmed", "declared", "measured"] {
        if let Some(value) = spec[layer].get(key) {
            return value;
        }
    }
    spec.get(key).unwrap_or(&spec["inferred"][key])
}

fn list(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn names(value: &Value) -> Result<Vec<&str>> {
    list(value)
        .iter()
        .map(|v| {
            v.as_str()
                .or_else(|| v["name"].as_str())
                .filter(|s| !s.is_empty())
                .ok_or("Missing name in interface")
        })
        .collect()
}

fn single_shape(port: &Value) -> &[Value] {
    match list(port) {
        [one] => list(&one["shape"]),
        _ => &[],
    }
}

fn outcome(name: &str, status: &str, message: impl AsRef<str>) -> Value {
    json!({"name": name, "status":status, "message":message.as_ref()})
}

fn equal(name: &str, expected: u64, found: u64) -> Value {
    if expected == found {
        outcome(name, "pass", format!("Both specify {expected}"))
    } else {
        outcome(name, "fail", format!("Expected {expected}, found {found}"))
    }
}

fn columns(model: &Value, data: &Value, checks: &mut Vec<Value>) -> Result<()> {
    let required = names(field(model, "columns"))?;
    if required.is_empty() && field(model, "input_modality") != "tabular" {
        return Ok(());
    }
    let fields = field(data, "fields");
    let all = names(fields)?;
    if all.is_empty() {
        checks.push(outcome("Columns", "unknown", "No measured column names"));
        return Ok(());
    }
    let confirmed = &data["confirmed"];
    let mut excluded = BTreeSet::new();
    for (role, name) in [
        ("label", "Label column"),
        ("split", "Split column"),
        ("id", "Id column"),
    ] {
        if let Some(selected) = field(data, role).as_str() {
            if confirmed.get(role).is_some() && !all.contains(&selected) {
                checks.push(outcome(name, "fail", format!("Missing {selected}")));
            }
            excluded.insert(selected);
        }
    }
    let available: Vec<_> = list(fields)
        .iter()
        .zip(all)
        .filter_map(|(f, n)| {
            if excluded.contains(n) {
                return None;
            }
            let role = match f["role"].as_str() {
                Some("target" | "label") => "label",
                Some("id") => "id",
                Some("split") => "split",
                _ => return Some(n),
            };
            confirmed.get(role).map(|_| n)
        })
        .collect();
    let seen: BTreeSet<_> = available.iter().copied().collect();
    let missing: Vec<_> = required
        .iter()
        .copied()
        .filter(|n| !seen.contains(n))
        .take(8)
        .collect();
    checks.push(if required.is_empty() {
        outcome("Columns", "unknown", "The model does not name its columns")
    } else if !missing.is_empty() {
        outcome("Columns", "fail", format!("Missing {}", missing.join(", ")))
    } else if required != available {
        outcome("Columns", "warning", "Select features in model order")
    } else {
        outcome(
            "Columns",
            "pass",
            format!("All {} columns match in order", required.len()),
        )
    });
    if let [_, width] = single_shape(field(model, "inputs")) {
        if let Some(n) = width.as_u64().filter(|&n| n > 0) {
            checks.push(equal("Input width", n, available.len() as u64));
        }
    }
    Ok(())
}

fn dimensions(model: &Value, data: &Value, complete: bool) -> Value {
    let size = field(model, "image_size");
    let (mut h, mut w) = match list(size) {
        [h, w] => (h, w),
        _ => (size, size),
    };
    let mut c = field(model, "num_channels");
    if let [_, a, b, z] = single_shape(field(model, "inputs")) {
        let channel = |v: &Value| matches!(v.as_u64(), Some(1 | 3 | 4));
        match field(model, "layout").as_str() {
            Some("NCHW") => (c, h, w) = (a, b, z),
            Some("NHWC") => (h, w, c) = (a, b, z),
            None if channel(a) && !channel(z) => (c, h, w) = (a, b, z),
            None if channel(z) && !channel(a) => (h, w, c) = (a, b, z),
            _ => {}
        }
    }
    let expected: Vec<_> = [("width", w), ("height", h), ("channels", c)]
        .into_iter()
        .filter_map(|(k, v)| v.as_u64().filter(|&n| n > 0).map(|n| (k, n)))
        .collect();
    let dims = list(field(data, "dimensions"));
    let name = "Input dimensions";
    if expected.is_empty() || dims.is_empty() {
        return outcome(
            name,
            "unknown",
            "Provide image dimensions and a fixed input layout",
        );
    }
    let mut missing = false;
    for dim in dims {
        for &(key, want) in &expected {
            match dim[key].as_u64() {
                Some(got) if got != want => {
                    return outcome(
                        name,
                        "fail",
                        format!("Expected {key} {want}, found {got}. No resize assumed."),
                    )
                }
                None => missing = true,
                _ => {}
            }
        }
    }
    if missing {
        outcome(name, "unknown", "Some dimensions are unavailable")
    } else if complete {
        outcome(name, "pass", "All measured dimensions match")
    } else {
        outcome(name, "warning", "Only the sampled dimensions match")
    }
}

fn classes(model: &Value, data: &Value, complete: bool, checks: &mut Vec<Value>) -> Result<()> {
    let expected = names(field(model, "classes"))?;
    let confirmed = &data["confirmed"];
    let changed = confirmed.get("label").is_some()
        && confirmed["label"] != data["label"]
        && confirmed.get("classes").is_none();
    let actual = if changed {
        vec![]
    } else {
        names(field(data, "classes"))?
    };
    let classification = field(model, "task") == "classification";
    let mut count = field(model, "num_labels")
        .as_u64()
        .filter(|&n| n > 0)
        .or_else(|| (!expected.is_empty()).then_some(expected.len() as u64));
    if count.is_none() && actual.is_empty() && !classification {
        return Ok(());
    }
    if classification {
        if let [_, width] = single_shape(field(model, "outputs")) {
            if let Some(n) = width.as_u64().filter(|&n| n > 1) {
                if let Some(k) = count.filter(|&k| k != n) {
                    checks.push(equal("Declared output width", k, n))
                }
                count = Some(n)
            }
        }
    }
    let ordered = !changed
        && (!list(&data["declared"]["classes"]).is_empty()
            || !list(&confirmed["classes"]).is_empty());
    let observed = if ordered || changed {
        actual.len() as u64
    } else {
        field(data, "class_count")
            .as_u64()
            .unwrap_or(actual.len() as u64)
    };
    checks.push(match count {
        Some(n) if observed > 0 && (complete || ordered || observed > n) => {
            equal("Output classes", n, observed)
        }
        _ => outcome(
            "Output classes",
            "unknown",
            "Output size or complete class count unavailable",
        ),
    });
    let name = "Class mapping";
    let labels: BTreeSet<_> = expected.iter().copied().collect();
    checks.push(if expected.is_empty() || actual.is_empty() {
        outcome(name, "unknown", "Declare both label orders")
    } else if actual.iter().any(|label| !labels.contains(label)) {
        outcome(name, "fail", "Some dataset classes have no model label")
    } else if !ordered {
        outcome(name, "unknown", "Dataset class order is unconfirmed")
    } else if actual != expected {
        outcome(name, "fail", "Label order or membership differs")
    } else {
        outcome(name, "pass", "Names and order match")
    });
    Ok(())
}

fn vocabulary(model: &Value, data: &Value, complete: bool, checks: &mut Vec<Value>) {
    let size = field(model, "vocab_size").as_u64().filter(|&n| n > 0);
    if size.is_none() && field(model, "input_modality") != "text" {
        return;
    }
    let name = "Tokenizer vocabulary";
    checks.push(match (size, field(model, "max_token_id").as_u64()) {
        (Some(n), Some(last)) if last >= n => outcome(
            name,
            "fail",
            format!("Token ID {last} exceeds the last embedding row {}", n - 1),
        ),
        (Some(n), Some(_)) => outcome(name, "pass", format!("Tokenizer IDs fit {n} embeddings")),
        _ => outcome(
            name,
            "unknown",
            "Tokenizer IDs or embedding capacity unavailable",
        ),
    });
    checks.push(match (size, field(data, "max_token_id").as_u64()) {
        (Some(n), Some(last)) if last >= n => outcome(
            "Dataset token IDs",
            "fail",
            "Some token IDs exceed embedding capacity",
        ),
        (Some(_), Some(_)) => outcome(
            "Dataset token IDs",
            if complete { "pass" } else { "warning" },
            "Observed IDs fit the embedding table",
        ),
        _ => outcome(
            "Text coverage",
            "unknown",
            "No dataset token IDs measured with this tokenizer",
        ),
    });
}

fn shown(report: &Value) -> &str {
    report["source"]["name"]
        .as_str()
        .and_then(|n| n.rsplit(['/', '\\']).next())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| report["kind"].as_str().unwrap_or_default())
}
fn quote(name: &str) -> String {
    if name
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || b"_@%+=:,./-".contains(&c))
    {
        name.to_owned()
    } else {
        format!("'{}'", name.replace('\'', "'\"'\"'"))
    }
}

pub fn compare(input: &[u8]) -> Result<Value> {
    if input.len() as u64 > MAX_BYTES {
        return Err("Use at most 4 MiB of interface metadata");
    }
    let [left, right]: [Value; 2] =
        serde_json::from_slice(input).map_err(|_| "Expected two Lens interfaces")?;
    if left["kind"] != "model"
        || right["kind"] != "dataset"
        || [&left, &right]
            .iter()
            .any(|r| r["schema_version"] != 1 || !r["spec"].is_object() || !r["checks"].is_array())
    {
        return Err("Expected a model and dataset with Lens schema v1");
    }
    let mut checks = vec![];
    if [&left, &right]
        .iter()
        .any(|r| r["source"]["evidence"] == "publisher")
    {
        checks.push(outcome(
            "Publisher adapter",
            "unknown",
            "Compatibility needs independently verified measurements.",
        ));
    } else {
        let model = &left["spec"];
        let data = &right["spec"];
        let sample = &right["coverage"]["sample"];
        let complete = sample["complete"] == true;
        let choices = field(data, "modalities");
        let choices = names(if choices.is_null() {
            &right["modalities"]
        } else {
            choices
        })?;
        let name = "Input modality";
        checks.push(match field(model, "input_modality").as_str() {
            Some(expected) if choices.contains(&expected) => outcome(name, "pass", expected),
            Some(expected) if !choices.is_empty() => outcome(
                name,
                "fail",
                format!("Expected {expected}, found {}", choices.join(", ")),
            ),
            _ => outcome(name, "unknown", "Confirm the input modality"),
        });
        columns(model, data, &mut checks)?;
        if field(model, "input_modality") == "image" {
            let dims = list(field(data, "dimensions"));
            let observed = dims
                .iter()
                .try_fold(0u64, |acc, d| acc.checked_add(d["count"].as_u64()?));
            let all = complete
                && !matches!((observed,sample["processed"].as_u64()),(Some(n),Some(m)) if n!=m);
            checks.push(dimensions(model, data, all))
        }
        classes(model, data, complete, &mut checks)?;
        vocabulary(model, data, complete, &mut checks);
        for report in [&left, &right] {
            checks.extend(list(&report["checks"]).iter().cloned());
        }
    }
    let mut status = "pass";
    for row in &checks {
        match row["status"].as_str() {
            Some("fail") => {
                status = "fail";
                break;
            }
            Some("warning") => status = "warning",
            Some("pass") => {}
            _ if status == "pass" => status = "unknown",
            _ => {}
        }
    }
    let (a, b) = (shown(&left), shown(&right));
    Ok(
        json!({"kind":"check","model":a,"dataset":b,"checks":checks,"status":status,
    "command":format!("lens check --json -- {} {}",quote(a),quote(b))}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair(model: Value, data: Value) -> Value {
        let reports = json!([
            {"schema_version":1,"kind":"model","spec":model,"checks":[],"source":{"name":"o'neil.pt"}},
            {"schema_version":1,"kind":"dataset","spec":data,"checks":[],"coverage":{"sample":{"complete":true,"processed":10}}}
        ]);
        compare(&serde_json::to_vec(&reports).unwrap()).unwrap()
    }
    #[test]
    fn class_count_is_not_the_length_of_a_bounded_preview() {
        let r = pair(
            json!({"input_modality":"image","num_labels":300}),
            json!({"modalities":["image"],"classes":["a"],"class_count":300}),
        );
        assert_eq!(r["checks"][2]["status"], "pass");
        assert_eq!(r["checks"][3]["status"], "unknown");
        assert_eq!(
            r["command"],
            "lens check --json -- 'o'\"'\"'neil.pt' dataset"
        );
    }
    #[test]
    fn dimensions_need_evidence_for_every_image() {
        let r = pair(
            json!({"input_modality":"image","image_size":10}),
            json!({"modalities":["image"],"dimensions":[{"width":10,"height":10,"count":9}]}),
        );
        assert_eq!(r["status"], "warning");
    }
    #[test]
    fn changing_the_label_clears_the_previous_mapping() {
        let r = pair(
            json!({"classes":["a","b"]}),
            json!({"classes":["a"],"label":"old","confirmed":{"label":"new"}}),
        );
        assert_eq!(r["status"], "unknown");
    }
}
