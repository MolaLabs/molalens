use super::*;

const INVALID: &str = "Invalid XGBoost metadata";
const LIMIT: usize = 10_000;

fn number(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| value.as_str()?.parse().ok())
}

pub fn metadata(source: &mut Source, mut bytes: Vec<u8>) -> Result<Value> {
    let binary = bytes.starts_with(b"{L");
    let encoding = if binary { "ubj" } else { "json" };
    if source.size > 2 << 20 {
        return Ok(json!({"encoding":encoding, "metadata_complete":false}));
    }
    let n = bytes.len() as u64;
    if n < source.size {
        bytes.extend(source.range(n, source.size - n)?);
    }
    let value = if binary {
        let mut reader = Ubj(&bytes);
        let value = reader.value(0, true, false)?;
        if !reader.0.is_empty() {
            return Err(INVALID);
        }
        value
    } else {
        serde_json::from_slice(&bytes).map_err(|_| INVALID)?
    };
    let learner = &value["learner"];
    let booster = &learner["gradient_booster"];
    let params = &learner["learner_model_param"];
    if !booster.is_object() && !params.is_object() {
        return Err(INVALID);
    }
    let names = &learner["feature_names"];
    let named = match names {
        Value::Array(cols) if cols.len() <= LIMIT && cols.iter().all(Value::is_string) => {
            cols.len()
        }
        Value::Null => 0,
        _ => return Err(INVALID),
    };
    let features = if params["num_feature"].is_null() {
        (named > 0).then_some(named as u64)
    } else {
        let n = number(&params["num_feature"]).ok_or(INVALID)?;
        if named != 0 && named as u64 != n {
            return Err(INVALID);
        }
        Some(n)
    };
    let booster = booster.get("gbtree").unwrap_or(booster);
    let mut result = json!({"encoding":encoding,"columns":names,
        "inputs":features.filter(|&n|n>0 && n<=LIMIT as u64).map(|n|json!([{"shape":[-1,n],"dtype":"float32"}]))});
    if let Some(n) = features {
        result["feature_count"] = json!(n);
    }
    if let Some(n) = number(&booster["model"]["gbtree_model_param"]["num_trees"]) {
        result["trees"] = json!(n);
    }
    if let Some(name) = learner["objective"]["name"].as_str() {
        result["objective"] = json!(name);
    }
    Ok(result)
}

// XGBoost writes length-prefixed keys and strings, counted arrays and packed numeric buffers.
struct Ubj<'a>(&'a [u8]);

impl<'a> Ubj<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (part, rest) = self.0.split_at_checked(n).ok_or(INVALID)?;
        self.0 = rest;
        Ok(part)
    }

    fn length(&mut self) -> Result<usize> {
        let n = match self.take(1)?[0] {
            b'U' => self.take(1)?[0] as i64,
            b'i' => self.take(1)?[0] as i8 as i64,
            b'I' => i16::from_be_bytes(self.take(2)?.try_into().unwrap()) as i64,
            b'l' => i32::from_be_bytes(self.take(4)?.try_into().unwrap()) as i64,
            b'L' => i64::from_be_bytes(self.take(8)?.try_into().unwrap()),
            _ => return Err(INVALID),
        };
        n.try_into().map_err(|_| INVALID)
    }

    fn text(&mut self) -> Result<&'a str> {
        let n = self.length()?;
        std::str::from_utf8(self.take(n)?).map_err(|_| INVALID)
    }

    fn value(&mut self, depth: usize, keep: bool, names: bool) -> Result<Value> {
        if depth > 32 {
            return Err(INVALID);
        }
        match self.take(1)?[0] {
            b'{' => {
                let mut fields = serde_json::Map::new();
                while self.0.first() != Some(&b'}') {
                    let key = self.text()?;
                    let wanted = keep
                        && matches!(
                            key,
                            "learner"
                                | "feature_names"
                                | "gradient_booster"
                                | "gbtree"
                                | "model"
                                | "gbtree_model_param"
                                | "num_trees"
                                | "learner_model_param"
                                | "num_feature"
                                | "objective"
                                | "name"
                        );
                    let v = self.value(depth + 1, wanted, wanted && key == "feature_names")?;
                    if wanted && fields.insert(key.into(), v).is_some() {
                        return Err(INVALID);
                    }
                }
                self.take(1)?;
                return Ok(Value::Object(fields));
            }
            b'[' => {
                let width = if self.0.first() == Some(&b'$') {
                    width(self.take(2)?[1])?
                } else {
                    0
                };
                if self.take(1)? != b"#" {
                    return Err(INVALID);
                }
                let count = self.length()?;
                if width != 0 {
                    self.take(count.checked_mul(width).ok_or(INVALID)?)?;
                } else {
                    if count > self.0.len() || names && count > LIMIT {
                        return Err(INVALID);
                    }
                    let mut items = Vec::new();
                    for _ in 0..count {
                        let item = self.value(depth + 1, names, false)?;
                        if names {
                            items.push(item);
                        }
                    }
                    return Ok(Value::Array(items));
                }
            }
            b'S' => {
                let text = self.text()?;
                if keep {
                    return Ok(json!(text));
                }
            }
            b'Z' | b'T' | b'F' => {}
            kind => {
                self.take(width(kind)?)?;
            }
        }
        Ok(Value::Null)
    }
}

fn width(kind: u8) -> Result<usize> {
    match kind {
        b'i' | b'U' | b'C' => Ok(1),
        b'I' => Ok(2),
        b'l' | b'd' => Ok(4),
        b'L' | b'D' => Ok(8),
        _ => Err(INVALID),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // XGBoost 3.4.1 save_raw(raw_format="ubj"), two rounds of binary classification.
    const MODEL: &[u8] = include_bytes!("../tests/fixtures/xgboost.ubj");

    fn inspect(bytes: &[u8]) -> Value {
        probe("model.xgb", bytes.len() as u64, &mut |start, n| {
            Some(bytes[start as usize..start as usize + n].to_vec())
        })
    }

    #[test]
    fn ubj_and_json_describe_the_same_booster() {
        let doc = json!({"learner":{
            "learner_model_param":{"num_feature":"2"},
            "gradient_booster":{"model":{"gbtree_model_param":{"num_trees":"2"}}},
            "objective":{"name":"binary:logistic"},
            "feature_names":["age","cycles"]
        }});
        for (bytes, encoding) in [(MODEL, "ubj"), (doc.to_string().as_bytes(), "json")] {
            let result = inspect(bytes);
            assert_eq!(
                result["structure"],
                json!({
                    "format":"xgboost","encoding":encoding, "columns":["age","cycles"],
                    "inputs":[{"shape":[-1,2],"dtype":"float32"}],"feature_count":2,
                    "trees":2,"objective":"binary:logistic"
                })
            );
        }
    }

    #[test]
    fn missing_metadata_stays_unknown() {
        let result = inspect(
            br#"{"learner":{"learner_model_param":{"num_feature":"2"},"feature_names":[]}}"#,
        );
        let g = &result["structure"];
        assert_eq!(g["inputs"][0]["shape"], json!([-1, 2]));
        assert!(g["trees"].is_null() && g["objective"].is_null());
        let unnamed = inspect(br#"{"learner":{"gradient_booster":{}}}"#);
        assert!(unnamed["structure"]["inputs"].is_null());
    }

    #[test]
    fn invalid_lengths_or_conflicting_widths_are_refused() {
        let mut bad = MODEL.to_vec();
        let pos = bad.windows(3).position(|w| w == b"[#L").unwrap() + 3;
        bad[pos..pos + 8].fill(255);
        assert_eq!(inspect(&bad)["error"], INVALID);
        assert_eq!(inspect(&MODEL[..MODEL.len() - 1])["error"], INVALID);
        assert_eq!(inspect(br#"{"learner":{"learner_model_param":{"num_feature":"2"},"feature_names":["age"]}}"#)["error"], INVALID);
    }
}
