use lens_reader::{inspect_files, probe};
use serde_json::Value;

fn inspect(name: &str, data: &[u8]) -> Value {
    probe(name, data.len() as u64, &mut |start, length| {
        let start = start as usize;
        Some(data[start..start + length].to_vec())
    })
}

#[test]
fn rejects_short_reads_and_large_offsets() {
    let bad = probe("a.parquet", u64::MAX, &mut |_, _| Some(vec![]));
    assert_eq!(bad["error"], "Could not read requested range");
    let mut bad = u64::MAX.to_le_bytes().to_vec();
    bad.extend_from_slice(b"{}");
    assert_eq!(
        inspect("w.safetensors", &bad)["error"],
        "Safetensors header exceeds 2 MiB"
    );
    let mut parquet = b"PAR1invalid".to_vec();
    parquet.extend_from_slice(&u32::MAX.to_le_bytes());
    parquet.extend_from_slice(b"PAR1");
    assert!(inspect("x.parquet", &parquet)["error"].is_string());
}

#[test]
fn rejects_overlapping_tensor_spans() {
    let meta = br#"{"x":{"shape":[1],"dtype":"F32","data_offsets":[0,4]},"y":{"shape":[1],"dtype":"F32","data_offsets":[0,4]}}"#;
    let mut data = (meta.len() as u64).to_le_bytes().to_vec();
    data.extend_from_slice(meta);
    data.extend_from_slice(&[0; 8]);
    assert_eq!(
        inspect("w.safetensors", &data)["error"],
        "Overlapping or missing tensor bytes"
    );
}

#[test]
fn rejects_path_escapes_before_open() {
    for name in ["/private", "dir/../x", "C:/file", "./a", "a//b"] {
        let r = inspect_files(&[(name.into(), 1)], &mut |_, _, _| {
            panic!("unexpected read")
        });
        assert!(r["error"].is_string());
    }
}

#[test]
fn reads_pretty_printed_config() {
    let config = br#"{
        "model_type":"tiny",
        "architectures":["TinyForCausalLM"]
    }"#;
    let report = inspect("config.json", config);
    assert_eq!(report["spec"]["inferred"]["task"], "text-generation");
}
