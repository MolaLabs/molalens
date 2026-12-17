//! Bounded source identification. The host supplies exact byte ranges.
mod archive;
pub mod checkpoint;
pub mod compatibility;
pub mod dataset;
mod gguf;
pub mod metrics;
mod onnx;
mod parquet;
mod pickle;
pub mod schema;
pub mod text;
mod torch_export;
#[cfg(target_arch = "wasm32")]
mod wasm;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
type Result<T> = std::result::Result<T, &'static str>;
const MAX_BYTES: u64 = 4 * 1024 * 1024;
const MAX_REQUESTS: usize = 64;

struct Source<'a> {
    size: u64,
    read: &'a mut dyn FnMut(u64, usize) -> Option<Vec<u8>>,
    ranges: Vec<(u64, u64)>,
    bytes: u64,
    digest: Sha256,
}
impl Source<'_> {
    fn range(&mut self, offset: u64, n: u64) -> Result<Vec<u8>> {
        if offset > self.size || n > self.size - offset {
            return Err("Invalid source offset");
        }
        if n > MAX_BYTES - self.bytes || self.ranges.len() >= MAX_REQUESTS {
            return Err("Metadata exceeds the probe budget. Inspect locally.");
        }
        let bytes = (self.read)(offset, n as usize)
            .filter(|v| v.len() as u64 == n)
            .ok_or("Could not read requested range")?;
        self.bytes += n;
        self.ranges.push((offset, n));
        self.digest.update(offset.to_le_bytes());
        self.digest.update(n.to_le_bytes());
        self.digest.update(&bytes);
        Ok(bytes)
    }
}
fn slice(b: &[u8], i: usize, n: usize) -> Result<&[u8]> {
    b.get(i..)
        .and_then(|v| v.get(..n))
        .ok_or("Truncated metadata")
}
fn safe_path(s: &str) -> bool {
    !s.is_empty()
        && !s.contains(['\\', ':', '\0'])
        && !s.split('/').any(|c| matches!(c, "" | "." | ".."))
}
fn extension(name: &str) -> String {
    name.rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default()
}
fn is_image(e: &str) -> bool {
    matches!(
        e,
        "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "tif" | "tiff"
    )
}
fn tensor_size(layer: &Value) -> Result<Option<u64>> {
    let shape = layer["shape"]
        .as_array()
        .filter(|v| v.len() <= 32)
        .ok_or("Invalid tensor shape")?;
    let mut n = 1u64;
    for d in shape {
        n = n
            .checked_mul(d.as_u64().ok_or("Invalid dimension")?)
            .ok_or("Tensor too large")?;
    }
    let width = match layer["dtype"].as_str() {
        Some("F8_E4M3" | "F8_E5M2") => 1,
        Some(dtype) => match metrics::width(dtype) {
            Ok(bytes) => bytes as u64,
            Err(_) => return Ok(None),
        },
        None => return Err("Missing tensor dtype"),
    };
    Ok(Some(n.checked_mul(width).ok_or("Tensor too large")?))
}
fn safetensors(source: &mut Source, len: u64) -> Result<Value> {
    if len > 2 * 1024 * 1024 {
        return Err("Safetensors header exceeds 2 MiB");
    }
    let buf = source.range(8, len)?;
    let v: Value = serde_json::from_slice(&buf).map_err(|_| "Invalid safetensors header")?;
    let map = v
        .as_object()
        .filter(|m| m.len() <= 8193)
        .ok_or("Invalid or oversized tensor map")?;
    let mut layers = vec![];
    let mut spans = vec![];
    for (name, t) in map {
        if name == "__metadata__" {
            continue;
        }
        let at = |i: usize| {
            t["data_offsets"][i]
                .as_u64()
                .ok_or("Missing tensor offsets")
        };
        let (a, b) = (at(0)?, at(1)?);
        if name.len() > 1024
            || !t["dtype"].is_string()
            || a > b
            || b > source.size - 8 - len
            || tensor_size(t)?.is_some_and(|n| n != b - a)
        {
            return Err("Invalid tensor extent");
        }
        spans.push((a, b));
        layers.push(json!({"name":name,"shape":t["shape"],"dtype":t["dtype"],"offset":a+8+len,"length":b-a}));
    }
    spans.sort_unstable();
    let mut end = 0;
    for (a, b) in spans {
        if a != end {
            return Err("Overlapping or missing tensor bytes");
        }
        end = b
    }
    if end != source.size - 8 - len || layers.is_empty() {
        return Err("Incomplete tensor index");
    }
    Ok(json!({"layers":layers}))
}

fn table(bytes: &[u8], ext: &str, complete: bool) -> Result<(&'static str, Value)> {
    let header = bytes.split(|&v| v == 10).next().unwrap_or_default();
    let tab = header.contains(&9) && (!header.contains(&b',') || ext == "tsv");
    let sep = if tab { 9 } else { b',' };
    if bytes.contains(&0) || (!header.contains(&sep) && !matches!(ext, "csv" | "tsv")) {
        return Err("Unknown format");
    }
    let mut csv = csv::ReaderBuilder::new().delimiter(sep).from_reader(bytes);
    let names = csv.headers().map_err(|_| "Invalid CSV header")?.clone();
    if names.is_empty()
        || names.len() > 4096
        || names.iter().any(|s| s.is_empty() || s.len() > 1024)
    {
        return Err("Invalid or oversized CSV header");
    }
    let mut prefix = text::Prefix::default();
    let split = names.iter().position(|name| dataset::role(name) == "split");
    let plain = names.iter().position(|name| dataset::role(name) == "text");
    let mut types = vec!["unknown"; names.len()];
    let mut row = csv::StringRecord::new();
    loop {
        let next = csv.read_record(&mut row);
        if !complete && csv.position().byte() >= bytes.len() as u64 && !bytes.ends_with(b"\n") {
            break;
        }
        if !next.map_err(|_| "Malformed table row")? {
            break;
        }
        if let Some(value) = split.and_then(|i| row.get(i)) {
            prefix.split(value);
        }
        if let Some(value) = plain.and_then(|i| row.get(i)) {
            prefix.text(
                &if value.is_empty() {
                    Value::Null
                } else {
                    json!(value)
                },
                false,
            );
        }
        for (v, t) in row.iter().zip(&mut types) {
            if v.is_empty() {
                continue;
            }
            let k = if v.parse::<i64>().is_ok() {
                "int64"
            } else if v.parse::<f64>().is_ok() {
                "float64"
            } else if matches!(v, "true" | "false") {
                "bool"
            } else {
                "string"
            };
            *t = match (*t, k) {
                ("unknown", _) => k,
                (a, b) if a == b => k,
                ("int64", "float64") | ("float64", "int64") => "float64",
                _ => "string",
            };
        }
        prefix.rows += 1;
    }
    if prefix.rows == 0 && !matches!(ext, "csv" | "tsv") {
        return Err("Insufficient delimited records");
    }
    let fields = names
        .iter()
        .zip(types)
        .map(|(name, t)| json!({"name":name,"type":t}))
        .collect::<Vec<_>>();
    Ok((
        if tab { "tsv" } else { "csv" },
        prefix.structure(fields, complete),
    ))
}

struct Detection(&'static str, &'static str, &'static str, Value);
fn detect(s: &mut Source, name: &str) -> Result<Detection> {
    let ext = extension(name);
    let ext = ext.as_str();
    let first = s.range(0, s.size.min(16))?;
    let model = |fmt, data| Detection("model", fmt, "", data);
    let dataset = |fmt, m, data| Detection("dataset", fmt, m, data);
    if first.starts_with(b"PAR1") {
        let trailer = s.range(s.size.checked_sub(8).ok_or("Missing Parquet trailer")?, 8)?;
        if &trailer[4..] != b"PAR1" {
            return Err("Invalid Parquet footer signature");
        }
        let len = u32::from_le_bytes(trailer[..4].try_into().unwrap()) as u64;
        if len > MAX_BYTES - 24 {
            return Err("Parquet footer exceeds 4 MiB. Inspect locally.");
        }
        if len + 12 > s.size {
            return Err("Invalid footer length");
        }
        let buf = s.range(s.size - 8 - len, len)?;
        let meta = parquet::metadata(&buf)?;
        let text = meta["fields"].as_array().unwrap().iter().any(|f| {
            matches!(
                f["name"].as_str(),
                Some("text" | "messages" | "conversation")
            )
        });
        return Ok(dataset(
            "parquet",
            if text { "text" } else { "tabular" },
            meta,
        ));
    }
    if first.starts_with(b"PK\x03\x04") {
        let data = archive::inspect(s)?;
        if data["exported"] == true {
            return Ok(model("torch-export", data));
        }
        if data["safe_mode"] == true {
            return Ok(model("torch", data));
        }
        if data["images"].as_u64().unwrap_or(0) > 0 {
            return Ok(dataset("zip", "image", data));
        }
        return Err("No supported images or Torch index in ZIP");
    }
    if first.starts_with(b"GGUF") {
        let buf = s.range(0, s.size.min(2 * 1024 * 1024))?;
        return Ok(model("gguf", gguf::inspect(&buf, s.size)?));
    }
    if first.len() >= 8
        && (ext == "safetensors" || first.get(8) == Some(&b'{') && first[4..8] == [0; 4])
    {
        let n = u64::from_le_bytes(first[..8].try_into().unwrap());
        return Ok(model("safetensors", safetensors(s, n)?));
    }
    if ext == "joblib" && first.starts_with(&[0x78]) {
        use std::io::Read;
        let bytes = s.range(0, s.size.min(1_048_576))?;
        let mut data = vec![];
        flate2::read::ZlibDecoder::new(&bytes[..])
            .take(1_048_576)
            .read_to_end(&mut data)
            .map_err(|_| "Invalid compressed joblib file")?;
        if !data.starts_with(&[128]) {
            return Err("Unsupported joblib encoding");
        }
        return Ok(model("pickle", pickle::inspect(&data)?));
    }
    if first.starts_with(&[128])
        || matches!(ext, "pkl" | "pickle" | "joblib") && matches!(first.first(), Some(b'c' | b'('))
    {
        let info = pickle::inspect(&s.range(0, s.size.min(1_048_576))?)?;
        return Ok(model(
            if info["legacy"] == true {
                "torch-legacy"
            } else {
                "pickle"
            },
            info,
        ));
    }
    if first.starts_with(&[8]) || ext == "onnx" {
        return Ok(model(
            "onnx",
            onnx::graph(&s.range(0, s.size.min(2 * 1024 * 1024))?)?,
        ));
    }
    let magic = if first.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if first.starts_with(&[255, 216, 255]) {
        Some("jpeg")
    } else if first.starts_with(b"GIF8") {
        Some("gif")
    } else if first.starts_with(b"BM") {
        Some("bmp")
    } else if first.get(8..12) == Some(b"WEBP") {
        Some("webp")
    } else if first.starts_with(b"II*\0") || first.starts_with(b"MM\0*") {
        Some("tiff")
    } else {
        None
    };
    if let Some(fmt) = magic {
        return Ok(dataset(fmt, "image", json!({})));
    }
    if first.starts_with(b"ARROW1")
        || first.starts_with(&[255; 4]) && matches!(ext, "ipc" | "arrow")
    {
        return Ok(dataset("arrow", "tabular", json!({})));
    }
    for (fmt, modality) in [
        ("wav", "audio"),
        ("flac", "audio"),
        ("mp4", "video"),
        ("m4v", "video"),
        ("mov", "video"),
        ("las", "3d"),
        ("laz", "3d"),
        ("xyz", "3d"),
        ("ply", "3d"),
    ] {
        if ext == fmt && !first.is_empty() {
            return Ok(dataset(fmt, modality, json!({"extension_only":true})));
        }
    }
    let mut n = s.size.min(65536);
    let mut prefix = s.range(0, n)?;
    if matches!(ext, "jsonl" | "ndjson") && n < s.size && !prefix.contains(&b'\n') {
        let longer = s.size.min(1 << 20);
        prefix.extend(s.range(n, longer - n)?);
        n = longer;
    }
    if matches!(ext, "jsonl" | "ndjson")
        && prefix.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{')
    {
        let data = text::json_lines(&prefix, n == s.size)?;
        return Ok(dataset("jsonl", text::modality(&data), data));
    }
    let text = String::from_utf8_lossy(&prefix);
    if text.starts_with("tree\nversion=") || text.starts_with("tree\r\nversion=") {
        let header = text.split("\nTree=").next().unwrap_or_default();
        let field = |key: &str| header.lines().find_map(|line| line.strip_prefix(key));
        let names = field("feature_names=")
            .ok_or("Missing LightGBM features")?
            .split_whitespace()
            .collect::<Vec<_>>();
        let count = field("max_feature_idx=")
            .and_then(|v| v.parse::<usize>().ok())
            .and_then(|v| v.checked_add(1));
        if count != Some(names.len()) || names.is_empty() || names.len() > 10000 {
            return Err("Invalid LightGBM feature count");
        }
        let trees = field("tree_sizes=").map(|s| s.split_whitespace().count());
        let objective = field("objective=").and_then(|s| s.split_whitespace().next());
        return Ok(model(
            "lightgbm",
            json!({"columns":names,"trees":trees,"objective":objective,"inputs":[{"shape":[-1,names.len()],"dtype":"float32"}]}),
        ));
    }
    if text.trim_start().starts_with('{') {
        if text.contains("learner")
            && (text.contains("gradient_booster") || text.contains("learner_model_param"))
        {
            let value: Value = serde_json::from_slice(&prefix).unwrap_or_default();
            let learner = &value["learner"];
            let count = learner["learner_model_param"]["num_feature"]
                .as_str()
                .and_then(|x| x.parse::<usize>().ok())
                .filter(|n| *n <= 10000);
            return Ok(model(
                "xgboost",
                json!({"encoding":if text.trim_start().starts_with("{\""){"json"}else{"ubj"},"columns":learner["feature_names"],"inputs":count.map(|n|json!([{"shape":[-1,n],"dtype":"float32"}]))}),
            ));
        }
        let obj: Value = serde_json::from_slice(&prefix)
            .or_else(|_| serde_json::from_str(text.lines().next().unwrap_or("")))
            .map_err(|_| "Invalid or incomplete JSON record")?;
        if obj["images"].is_array() && obj["annotations"].is_array() {
            return Ok(dataset("coco", "image", json!({})));
        }
        if name == "config.json" && obj["model_type"].is_string() {
            return Ok(model(
                "transformers",
                json!({"model_type":obj["model_type"],"architectures":obj["architectures"],"remote_code":!obj["auto_map"].is_null()}),
            ));
        }
        if text.lines().count() > 1 {
            let data = text::json_lines(&prefix, n == s.size)?;
            return Ok(dataset("jsonl", text::modality(&data), data));
        }
        return Err("Unrecognized JSON document");
    }
    let (fmt, meta) = table(&prefix, ext, s.size == n)?;
    Ok(dataset(fmt, text::modality(&meta), meta))
}

pub fn probe(name: &str, size: u64, read: &mut dyn FnMut(u64, usize) -> Option<Vec<u8>>) -> Value {
    let mut source = Source {
        size,
        read,
        ranges: vec![],
        bytes: 0,
        digest: Sha256::new(),
    };
    source.digest.update(size.to_le_bytes());
    let mut warnings = vec![];
    let Detection(kind, fmt, modality, mut structure) = match detect(&mut source, name) {
        Ok(d) => d,
        Err(message) => {
            return json!({"error":message,"ranges":source.ranges,"bytes_read":source.bytes})
        }
    };
    structure["format"] = json!(fmt);
    if structure["safe_mode"] == true {
        warnings.push("Safe mode. Pickle instructions were not executed.");
        if structure["metadata_complete"] != true {
            warnings.push("Unsupported pickle instructions. Metadata is partial.")
        }
    }
    let weak = structure["extension_only"] == true;
    if weak {
        warnings.push("Identification based on file extension only.")
    }
    let modalities: Vec<_> = (!modality.is_empty())
        .then_some(modality)
        .into_iter()
        .collect();
    let mut inferred = json!({"fields":structure["fields"],"inputs":structure["inputs"],"outputs":structure["outputs"]});
    if let Some(architectures) = structure["architectures"].as_array() {
        for name in architectures.iter().take(32).filter_map(Value::as_str) {
            if name.ends_with("ForCausalLM") || name.ends_with("ForConditionalGeneration") {
                inferred["task"] = json!("text-generation");
                inferred["input_modality"] = json!("text");
                inferred["output_modality"] = json!("text");
                break;
            }
        }
    }
    if let Some(splits) = structure["prefix"]["splits"].as_array() {
        inferred["splits"] = json!(splits);
    }
    if let Some(fields) = structure["fields"].as_array() {
        let mut labels = fields
            .iter()
            .filter_map(|f| f["name"].as_str())
            .filter(|n| dataset::role(n) == "label");
        if let (Some(label), None) = (labels.next(), labels.next()) {
            inferred["label"] = json!(label);
        }
    }
    let report = json!({
        "schema_version":1,"kind":kind,"modalities":modalities,"structure":structure,
        "stats":{},"warnings":warnings,"spec":{"inferred":inferred,"declared":{},"confirmed":{}},
        "previews":[],"source":{"name":name,"size_bytes":size,"probe_sha256":format!("{:x}",source.digest.finalize())},
        "settings":{"operation":"identify","max_bytes":MAX_BYTES,"max_requests":MAX_REQUESTS},
        "capabilities":["identify"],"checks":[],"coverage":{"identify":{"method":"ranges","processed":source.bytes,"total":size,"unit":"bytes","complete":!weak,"ranges":source.ranges}},
        "sidecars":[],"candidates":[{"format":fmt,"confidence":if weak{"low"}else{"high"},"evidence":if weak{"extension"}else if fmt=="parquet"{"Parquet footer"}else{"header"}}]
    });
    if serde_json::to_vec(&report).map_or(true, |v| v.len() > 4 * 1024 * 1024) {
        return json!({"error":"Report metadata exceeds 4 MiB"});
    }
    report
}

pub fn inspect_files(
    files: &[(String, u64)],
    read: &mut dyn FnMut(usize, u64, usize) -> Option<Vec<u8>>,
) -> Value {
    if files.is_empty()
        || files.len() > 10000
        || files.iter().any(|(p, _)| p.len() > 4096 || !safe_path(p))
    {
        return json!({"error":"Choose 1–10,000 files with safe relative paths"});
    }
    if files
        .iter()
        .map(|(p, _)| p)
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        != files.len()
    {
        return json!({"error":"Duplicate relative paths in the selected files"});
    }
    if files.len() == 1 {
        let (path, size) = &files[0];
        return probe(
            path.rsplit('/').next().unwrap(),
            *size,
            &mut |offset, length| read(0, offset, length),
        );
    }
    let mut ranked = files
        .iter()
        .enumerate()
        .map(|(i, (path, size))| {
            let ext = extension(path);
            let rank = match ext.as_str() {
                "safetensors" | "onnx" | "pt" | "pt2" | "gguf" | "pkl" | "joblib" => 0,
                _ if is_image(&ext) => 1,
                "parquet" | "pq" | "csv" | "tsv" | "jsonl" | "ndjson" => 2,
                "bin" | "pth" | "xgb" | "ubj" => 3,
                _ => 4,
            };
            (rank, path, i, *size)
        })
        .collect::<Vec<_>>();
    ranked.sort_unstable();
    let mut digest = Sha256::new();
    let mut total = 0u64;
    for (_, path, _, size) in &ranked {
        digest.update((path.len() as u64).to_le_bytes());
        digest.update(path.as_bytes());
        digest.update(size.to_le_bytes());
        total = total.saturating_add(*size);
    }
    let mut remaining = MAX_BYTES;
    let mut attempts = 0;
    let mut ranges = vec![];
    let mut inspect = |i: usize, path: &str, size: u64| {
        probe(path.rsplit('/').next().unwrap(), size, &mut |start, len| {
            if len as u64 > remaining || attempts >= MAX_REQUESTS {
                return None;
            }
            attempts += 1;
            remaining -= len as u64;
            ranges.push((i, start, len));
            read(i, start, len)
        })
    };
    for (_, path, i, size) in ranked.iter().take(16) {
        let mut r = inspect(*i, path, *size);
        if r.get("error").is_some() {
            continue;
        }
        let mut method = "representative file";
        if r["structure"]["format"] == "safetensors" {
            if let Some((j, (_, length))) =
                files.iter().enumerate().find(|(_, f)| f.0 == "config.json")
            {
                let config = inspect(j, "config.json", *length);
                if config["structure"]["format"] == "transformers" {
                    digest.update(
                        config["source"]["probe_sha256"]
                            .as_str()
                            .unwrap_or_default(),
                    );
                    r["structure"]["config"] = config["structure"].clone();
                    r["spec"] = config["spec"].clone();
                    r["candidates"] = json!([{"format":"transformers","confidence":"high","evidence":"config and weights"},{"format":"safetensors","confidence":"high","evidence":"weight header"}]);
                    r["structure"]["format"] = json!("transformers");
                    method = "config and representative shard";
                }
            }
        }
        if r["modalities"] == json!(["image"]) && r["structure"]["format"] != "zip" {
            let mut splits = std::collections::BTreeSet::new();
            for (_, name, _, _) in &ranked {
                if is_image(&extension(name)) {
                    if let (Some(split), _) = dataset::image_roles(name) {
                        splits.insert(split);
                    }
                }
            }
            if !splits.is_empty() {
                r["spec"]["inferred"]["splits"] = json!(splits);
            }
            r["structure"]["format"] = json!("imagefolder");
            r["candidates"] = json!([{"format":"imagefolder","confidence":"high","evidence":"image signature and relative paths"}]);
            for (_, name, j, length) in ranked
                .iter()
                .filter(|(_, name, _, _)| extension(name) == "json")
                .take(4)
            {
                let annotation = inspect(*j, name, *length);
                if annotation["structure"]["format"] == "coco" {
                    digest.update(
                        annotation["source"]["probe_sha256"]
                            .as_str()
                            .unwrap_or_default(),
                    );
                    r["structure"]["format"] = json!("coco");
                    r["structure"]["annotations"] = json!(name);
                    r["candidates"] = json!([
                        {"format":"coco","confidence":"high","evidence":"image signature and COCO annotations"},
                        {"format":"imagefolder","confidence":"medium","evidence":"image paths"}
                    ]);
                    method = "annotation file and representative image";
                    break;
                }
            }
        }
        let representative = r["structure"].take();
        r["structure"] =
            json!({"format":representative["format"],"representative":representative,"path":path});
        digest.update(r["source"]["probe_sha256"].as_str().unwrap_or_default());
        r["source"] = json!({"name":"folder","size_bytes":total,"files":files.len(),"probe_sha256":format!("{:x}",digest.finalize())});
        r["coverage"]["identify"] = json!({"method":method,"processed":MAX_BYTES-remaining,"total":total,"unit":"bytes","complete":false,"ranges":ranges});
        if let Some(warnings) = r["warnings"].as_array_mut() {
            warnings.push(json!(
                "Partial folder inspection. Counts for one file do not describe the folder."
            ));
        }
        return r;
    }
    json!({"error":"No supported source in the first 16 candidates"})
}
