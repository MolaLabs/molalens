use super::*;
use std::io::Read;

fn u16_at(b: &[u8], i: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(slice(b, i, 2)?.try_into().unwrap()))
}
fn u32_at(b: &[u8], i: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(slice(b, i, 4)?.try_into().unwrap()))
}

pub fn inspect(source: &mut Source) -> Result<Value> {
    let n = source.size.min(65557);
    let tail = source.range(source.size - n, n)?;
    let end = tail
        .windows(4)
        .rposition(|w| w == b"PK\x05\x06")
        .ok_or("Missing ZIP directory")?;
    let count = u16_at(&tail, end + 10)?;
    let length = u32_at(&tail, end + 12)? as u64;
    let offset = u32_at(&tail, end + 16)? as u64;
    if count > 4096 || length > 1_048_576 || offset == u32::MAX as u64 {
        return Err("ZIP64 or oversized directory. Inspect locally.");
    }
    let dir = source.range(offset, length)?;
    let mut at = 0;
    let mut entries = vec![];
    let mut seen = std::collections::BTreeSet::new();
    let mut torch = None;
    let mut program = None;
    let mut weights = Value::Null;
    let mut images = 0;
    for _ in 0..count {
        let h = slice(&dir, at, 46)?;
        if !h.starts_with(b"PK\x01\x02") {
            return Err("Invalid central directory");
        }
        if u16_at(h, 8)? & 1 != 0 {
            return Err("Encrypted ZIP requires decryption before inspection");
        }
        let method = u16_at(h, 10)?;
        let compressed = u32_at(h, 20)? as u64;
        let length = u32_at(h, 24)? as u64;
        let len = u16_at(h, 28)? as usize;
        let local = u32_at(h, 42)? as u64;
        let name =
            std::str::from_utf8(slice(&dir, at + 46, len)?).map_err(|_| "Invalid ZIP name")?;
        at += 46 + len + u16_at(h, 30)? as usize + u16_at(h, 32)? as usize;
        if !safe_path(name.trim_end_matches('/')) || !seen.insert(name) {
            return Err("Unsafe or duplicate ZIP path");
        }
        if name.ends_with('/') {
            continue;
        }
        if is_image(extension(name).as_str()) {
            images += 1
        }
        let mut item = json!({"path":name,"length":length,"compressed":compressed,"method":method,"local_header":local});
        let graph =
            name.ends_with("/models/model.json") || name == "serialized_exported_program.json";
        let tensors = name.ends_with("/weights/model_weights_config.json");
        if graph
            || tensors
            || name.ends_with("/data.pkl")
            || name == "data.pkl"
            || name.ends_with("/byteorder")
            || name.contains("/data/") && entries.len() < 32
        {
            let head = source.range(local, 30)?;
            if !head.starts_with(b"PK\x03\x04") || u16_at(&head, 8)? != method {
                return Err("Invalid ZIP local header");
            }
            let start = local + 30 + u16_at(&head, 26)? as u64 + u16_at(&head, 28)? as u64;
            if start + compressed > offset {
                return Err("Invalid ZIP offset");
            }
            item["offset"] = json!(start);
            if graph || tensors || name.ends_with("/data.pkl") || name == "data.pkl" {
                if length > 1_048_576 || compressed > 1_048_576 {
                    return Err("Torch archive member exceeds metadata budget");
                }
                let buf = source.range(start, compressed)?;
                let data = match method {
                    0 => buf,
                    8 => {
                        let mut out = vec![];
                        flate2::read::DeflateDecoder::new(&buf[..])
                            .take(length + 1)
                            .read_to_end(&mut out)
                            .map_err(|_| "Corrupt deflate stream")?;
                        out
                    }
                    _ => return Err("Unsupported Torch ZIP compression"),
                };
                if data.len() as u64 != length {
                    return Err("Invalid pickle length");
                }
                if graph || tensors {
                    let value: Value = serde_json::from_slice(&data)
                        .map_err(|_| "Invalid Torch export metadata")?;
                    if graph && value.get("graph_module").is_some() {
                        program = Some(value);
                    } else if tensors {
                        weights = value;
                    }
                } else {
                    torch = Some(pickle::inspect(&data)?);
                }
            }
        }
        entries.push(item);
    }
    if let Some(graph) = program {
        torch = Some(torch_export::inspect(&graph, &weights)?);
    }
    if let Some(info) = &mut torch {
        info["directory_offset"] = json!(offset);
    }
    let mut info = torch.unwrap_or_else(|| json!({"images":images}));
    info["members"] = json!(entries);
    Ok(info)
}
