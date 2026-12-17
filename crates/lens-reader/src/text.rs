//! Text and chat checks shared by the prefix reader and Arrow batches.
use crate::{dataset::role, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub fn inspect(value: &Value, chat: bool, max_characters: u64) -> Value {
    let mut issues = Vec::new();
    let mut length = 0u64;
    let mut record = if chat {
        let mut turns = vec![];
        if let Some(parts) = value.as_array() {
            for part in parts {
                let field = |key: &str, alias: &str| {
                    part.get(key)
                        .or_else(|| part.get(alias))
                        .and_then(Value::as_str)
                };
                match (field("role", "from"), field("content", "value")) {
                    (Some(speaker), Some(content)) => {
                        length += content.chars().count() as u64;
                        if content.trim().is_empty() {
                            issues.push("empty turn");
                        }
                        turns.push(json!({"role":speaker, "content":content}));
                    }
                    _ => issues.push("invalid turn"),
                }
            }
            if turns.is_empty() {
                issues.push("empty conversation");
            }
        } else {
            issues.push("invalid conversation");
        }
        json!({"turns":turns})
    } else {
        let text = value.as_str().unwrap_or_else(|| {
            issues.push("invalid text");
            ""
        });
        length = text.chars().count() as u64;
        json!({"text":text})
    };
    if length > max_characters {
        issues.push("long text");
    }
    record["length"] = json!(length);
    record["issues"] = json!(issues);
    record
}

#[derive(Default)]
pub(crate) struct Prefix {
    pub rows: u64,
    splits: BTreeSet<String>,
    clipped: bool,
    texts: u64,
    issues: BTreeMap<String, u64>,
    characters: u64,
}

impl Prefix {
    pub fn split(&mut self, value: &str) {
        if value.is_empty() || self.splits.contains(value) {
            return;
        }
        if self.splits.len() < 32 && value.len() <= 128 {
            self.splits.insert(value.to_owned());
        } else {
            self.clipped = true;
        }
    }

    pub fn text(&mut self, value: &Value, chat: bool) {
        let result = inspect(value, chat, 8192);
        self.texts += 1;
        self.characters += result["length"].as_u64().unwrap_or(0);
        let mut seen = BTreeSet::new();
        for issue in result["issues"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if seen.insert(issue) {
                *self.issues.entry(issue.to_owned()).or_default() += 1;
            }
        }
    }

    pub fn structure(self, fields: Vec<Value>, complete: bool) -> Value {
        let mut data = json!({"fields":fields,"rows":complete.then_some(self.rows),
            "prefix":{"processed":self.rows,"complete":complete,"unit":"records","method":"prefix"}});
        if !self.splits.is_empty() || self.clipped {
            data["prefix"]["splits"] = json!(self.splits);
            data["prefix"]["splits_clipped"] = json!(self.clipped);
        }
        if self.texts > 0 {
            data["prefix"]["text"] = json!({"records":self.texts, "characters":self.characters,
                "method":"Unicode code points in content only","max_characters":8192,"affected":self.issues});
        }
        data
    }
}

fn dtype(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "bool",
        Value::String(_) => "string",
        Value::Number(v) if v.is_i64() => "int64",
        Value::Number(v) if v.is_u64() => "uint64",
        Value::Number(_) => "float64",
        Value::Object(_) => "object",
        Value::Array(_) => "list",
        Value::Null => "unknown",
    }
}

pub(crate) fn json_lines(bytes: &[u8], complete: bool) -> Result<Value> {
    let mut prefix = Prefix::default();
    let mut types = BTreeMap::new();
    for line in bytes.split_inclusive(|&c| c == b'\n') {
        if !complete && !line.ends_with(b"\n") {
            break;
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let row: Value = serde_json::from_slice(line).map_err(|_| "Invalid JSONL record")?;
        let fields = row.as_object().ok_or("Expected one JSON object per line")?;
        let mut chat = None;
        let mut text = None;
        let mut split = None;
        for (name, value) in fields {
            if name.is_empty() || name.len() > 1024 {
                return Err("Invalid JSONL column name");
            }
            let t = types.entry(name.clone()).or_insert("unknown");
            let kind = dtype(value);
            *t = match (*t, kind) {
                ("unknown", _) => kind,
                (a, "unknown") => a,
                (a, b) if a == b => a,
                ("int64", "float64") | ("float64", "int64") => "float64",
                _ => "mixed",
            };
            if types.len() > 4096 {
                return Err("Too many JSONL columns");
            }
            match role(name) {
                "chat" if chat.is_none() => chat = Some(value),
                "text" if text.is_none() => text = Some(value),
                "split" if split.is_none() => split = Some(value),
                _ => {}
            }
        }
        if let Some(value) = chat.or(text) {
            prefix.text(value, chat.is_some());
        }
        if let Some(value) = split {
            match value {
                Value::String(s) => prefix.split(s),
                Value::Number(n) => prefix.split(&n.to_string()),
                _ => {}
            }
        }
        prefix.rows += 1;
    }
    if prefix.rows == 0 {
        return Err("No complete JSONL record in the prefix");
    }
    let fields = types
        .into_iter()
        .map(|(name, t)| json!({"name":name,"type":t}))
        .collect();
    Ok(prefix.structure(fields, complete))
}

pub(crate) fn modality(data: &Value) -> &'static str {
    if data["fields"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|f| f["name"].as_str())
        .any(|name| matches!(role(name), "text" | "chat"))
    {
        "text"
    } else {
        "tabular"
    }
}

pub fn record(encoded: &str, chat: bool, max_characters: u64) -> Result<String> {
    let value = serde_json::from_str(encoded).map_err(|_| "Invalid text or chat value")?;
    Ok(inspect(&value, chat, max_characters).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_last_record_has_no_vote() {
        let rows = b"{\"text\":\"hello\",\"split\":\"train\"}\n{\"text\":\"";
        let result = json_lines(rows, false).unwrap();
        assert_eq!(result["prefix"]["processed"], 1);
        assert!(result["rows"].is_null());
        assert_eq!(result["prefix"]["splits"], json!(["train"]));
        assert!(json_lines(rows, true).is_err());
    }
    #[test]
    fn chat_preserves_order_and_counts_code_points() {
        let value = json!([{"from":"human","value":"猫🐟"},{"role":"agent","content":" "},null]);
        let result = inspect(&value, true, 2);
        assert_eq!(result["length"], 3);
        assert_eq!(result["turns"][0]["role"], "human");
        assert_eq!(
            result["issues"],
            json!(["empty turn", "invalid turn", "long text"])
        );
    }
}
