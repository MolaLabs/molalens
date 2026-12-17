//! Resolve tensor storage after a safe probe. No model or archive member is executed.
use crate::{metrics, probe, safe_path, Result, MAX_BYTES};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

type Reader<'a> = dyn FnMut(u64, usize) -> Option<Vec<u8>> + 'a;
type Storage = BTreeMap<String, (u64, u64)>;
const MAX_EXACT: u64 = (1 << 53) - 1;

pub struct Checkpoint {
    pub name: String,
    pub layers: Vec<Value>,
    pub tensors: BTreeMap<String, Tensor>,
}

pub struct Tensor {
    pub count: u64,
    pub width: usize,
    pub offset: u64,
    pub span: u64,
    pub dtype: String,
    pub external: Option<String>,
    shape: Vec<u64>,
    strides: Vec<u64>,
}

fn read_exact(read: &mut Reader<'_>, offset: u64, length: usize) -> Result<Vec<u8>> {
    read(offset, length)
        .filter(|v| v.len() == length)
        .ok_or("Truncated tensor storage")
}

impl Tensor {
    pub fn strided(&self) -> bool {
        !self.strides.is_empty()
    }

    pub fn cost(&self, full: bool) -> (u64, u64) {
        if self.strided() {
            (self.span, self.span.div_ceil(MAX_BYTES))
        } else {
            let (n, calls) = metrics::cost(self.count, full);
            (n * self.width as u64, calls)
        }
    }

    pub fn range(&self, start: u64, n: usize) -> Result<(u64, usize)> {
        if n > 65_536 || start > self.count || n as u64 > self.count - start {
            return Err("Invalid tensor chunk");
        }
        let offset = self
            .offset
            .checked_add(start * self.width as u64)
            .ok_or("Invalid tensor offset")?;
        Ok((offset, n * self.width))
    }

    pub fn gather(&self, data: &[u8], start: u64, n: usize) -> Result<Vec<u8>> {
        let (_, length) = self.range(start, n)?;
        if !self.strided() || data.len() as u64 != self.span {
            return Err("Invalid strided storage");
        }
        let mut result = Vec::with_capacity(length);
        for index in start..start + n as u64 {
            let mut pos = index;
            let mut at = 0;
            for (&size, &stride) in self.shape.iter().zip(&self.strides).rev() {
                at += pos % size * stride;
                pos /= size;
            }
            result.extend_from_slice(&data[at as usize..at as usize + self.width]);
        }
        Ok(result)
    }

    pub fn chunk(
        &self,
        start: u64,
        n: usize,
        cache: &mut Vec<u8>,
        read: &mut Reader<'_>,
    ) -> Result<Vec<f64>> {
        let (offset, length) = self.range(start, n)?;
        let data = if self.strided() {
            while (cache.len() as u64) < self.span {
                let pos = cache.len() as u64;
                let size = (self.span - pos).min(MAX_BYTES) as usize;
                cache.extend(read_exact(read, self.offset + pos, size)?);
            }
            self.gather(cache, start, n)?
        } else {
            read_exact(read, offset, length)?
        };
        metrics::decode(&self.dtype, &data)
    }
}

fn integer(value: &Value) -> Result<u64> {
    value.as_u64().ok_or("Invalid tensor extent")
}

fn dims(values: &Value) -> Result<Vec<u64>> {
    let shape = values
        .as_array()
        .filter(|v| v.len() <= 32)
        .ok_or("Invalid tensor shape")?;
    shape
        .iter()
        .map(|d| {
            d.as_u64()
                .filter(|&n| n <= MAX_EXACT)
                .ok_or("Invalid tensor shape")
        })
        .collect()
}

fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or("Oversized tensor shape")
}

fn end(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or("Invalid tensor offset")
}

fn legacy(info: &Value, layers: &[Value], size: u64, read: &mut Reader<'_>) -> Result<Storage> {
    let mut storage = Storage::new();
    if info["metadata_complete"] != true {
        return Ok(storage);
    }
    let mut by_key = BTreeMap::new();
    for row in layers {
        if let Some(key) = row["storage"].as_str() {
            by_key.insert(key, row);
        }
    }
    let mut pos = integer(&info["payload"])?;
    let order = info["storage_order"]
        .as_array()
        .ok_or("Invalid storage order")?;
    if order.len() > 16384 {
        return Err("Too many storage entries");
    }
    for item in order {
        let key = item.as_str().ok_or("Invalid storage key")?;
        let Some(row) = by_key.get(key) else {
            break;
        };
        if end(pos, 8)? > size {
            return Err("Truncated legacy storage");
        }
        let count = u64::from_le_bytes(read_exact(read, pos, 8)?.try_into().unwrap());
        if count != integer(&row["storage_elements"])? {
            return Err("Torch storage size mismatch");
        }
        let width = metrics::width(row["dtype"].as_str().unwrap_or_default())?;
        let length = mul(count, width as u64)?;
        pos += 8;
        if storage.insert(key.to_owned(), (pos, length)).is_some() {
            return Err("Duplicate legacy storage");
        }
        pos = end(pos, length)?;
        if pos > size {
            return Err("Truncated legacy storage");
        }
    }
    Ok(storage)
}

fn archive(info: &Value, size: u64, read: &mut Reader<'_>) -> Result<Storage> {
    let mut storage = Storage::new();
    let Some(members) = info["members"].as_array() else {
        return Ok(storage);
    };
    if members.len() > 4096 {
        return Err("Too many ZIP members");
    }
    let mut offsets = BTreeSet::new();
    let directory = info["directory_offset"].as_u64().unwrap_or(size);
    if directory > size {
        return Err("Invalid ZIP directory offset");
    }
    offsets.insert(directory);
    for member in members {
        let at = integer(&member["local_header"])?;
        if at >= directory || !offsets.insert(at) {
            return Err("Overlapping ZIP entries");
        }
    }
    let mut remaining = MAX_BYTES;
    for member in members {
        let path = member["path"].as_str().ok_or("Missing ZIP path")?;
        let order = path.ends_with("/byteorder");
        let key = path.rsplit_once("/data/").map(|(_, key)| key);
        if key.is_none() && !order {
            continue;
        }
        let local = integer(&member["local_header"])?;
        let next = *offsets
            .range(local + 1..)
            .next()
            .ok_or("Invalid ZIP offset")?;
        let hlen = 30 + path.len();
        if hlen > 65565 || end(local, hlen as u64)? > next || (hlen as u64) > remaining {
            return Err("Invalid ZIP header length");
        }
        remaining -= hlen as u64;
        let h = read_exact(read, local, hlen)?;
        let short = |i: usize| u64::from(u16::from_le_bytes([h[i], h[i + 1]]));
        let method = integer(&member["method"])?;
        if !h.starts_with(b"PK\x03\x04")
            || short(6) & 1 != 0
            || short(8) != method
            || short(26) != path.len() as u64
            || &h[30..] != path.as_bytes()
        {
            return Err("Invalid ZIP local header");
        }
        let start = end(end(local, hlen as u64)?, short(28))?;
        let length = integer(&member["length"])?;
        let compressed = integer(&member["compressed"])?;
        if end(start, compressed)? > next || method == 0 && compressed != length {
            return Err("Invalid storage size");
        }
        if order {
            if method != 0 || length != 6 || read_exact(read, start, 6)? != b"little" {
                return Err("Unsupported tensor byte order");
            }
        } else if let Some(key) = key {
            if method == 0 && storage.insert(key.to_owned(), (start, length)).is_some() {
                return Err("Ambiguous tensor storage");
            }
        }
    }
    Ok(storage)
}

fn layout(
    row: &Value,
    shape: Vec<u64>,
    count: u64,
    storage: &Storage,
    size: u64,
    allow_external: bool,
) -> Result<Tensor> {
    let dtype = row["dtype"].as_str().ok_or("Missing dtype")?.to_owned();
    let width = metrics::width(&dtype)?;
    let bytes = mul(count, width as u64)?;
    let mut strides = Vec::new();
    let mut span = bytes;
    let mut external = None;
    let offset = if let Some(location) = row["external"]["location"].as_str() {
        if !allow_external {
            return Err("Select the model folder to read external tensors");
        }
        if !safe_path(location) {
            return Err("External tensor leaves selected source");
        }
        let number = |key: &str, default: u64| -> Result<u64> {
            match row["external"].get(key) {
                Some(v) => v
                    .as_str()
                    .and_then(|s| s.parse().ok())
                    .ok_or("Invalid external tensor extent"),
                None => Ok(default),
            }
        };
        if number("length", bytes)? != bytes {
            return Err("Tensor size does not match shape");
        }
        external = Some(location.to_owned());
        number("offset", 0)?
    } else if let Some(key) = row["storage"].as_str() {
        let &(base, length) = storage
            .get(key)
            .ok_or("Missing or compressed Torch storage")?;
        if length != mul(integer(&row["storage_elements"])?, width as u64)? {
            return Err("Torch storage size mismatch");
        }
        let start = mul(integer(&row["storage_offset"])?, width as u64)?;
        let steps = dims(&row["stride"])?;
        if steps.len() != shape.len() {
            return Err("Invalid tensor stride");
        }
        let mut expected = 1;
        let mut contiguous = true;
        for (&dim, &stride) in shape.iter().zip(&steps).rev() {
            if dim > 1 && stride != expected {
                contiguous = false;
            }
            expected = mul(expected, dim)?;
        }
        if !contiguous && count > 0 {
            strides = steps
                .into_iter()
                .map(|s| mul(s, width as u64))
                .collect::<Result<Vec<_>>>()?;
            let mut axes: Vec<_> = strides.iter().zip(&shape).collect();
            axes.sort_unstable();
            span = width as u64;
            for (&stride, &dim) in axes {
                if dim > 1 && stride < span {
                    return Err("Overlapping tensor strides");
                }
                span = end(span, mul(dim - 1, stride)?)?;
            }
            if span > 16 << 20 {
                return Err("Strided storage exceeds limit");
            }
        }
        if end(start, span)? > length {
            return Err("Tensor range outside the selected file");
        }
        end(base, start)?
    } else {
        let at = row["offset"].as_u64().ok_or("No readable weight range")?;
        if row["length"].as_u64() != Some(bytes) {
            return Err("Tensor size does not match shape");
        }
        at
    };
    if end(offset, span)? > size && external.is_none() {
        return Err("Tensor range outside the selected file");
    }
    Ok(Tensor {
        count,
        width,
        offset,
        span,
        dtype,
        shape,
        strides,
        external,
    })
}

fn resolve(
    name: &str,
    size: u64,
    info: &Value,
    allow_external: bool,
    read: &mut Reader<'_>,
) -> Result<Checkpoint> {
    let layers = info["layers"].as_array().ok_or("Missing tensors")?;
    if layers.len() > 16_384 {
        return Err("Model exceeds the tensor limit");
    }
    let storage = if info["legacy"] == true {
        legacy(info, layers, size, read)
    } else {
        archive(info, size, read)
    };
    let mut seen = BTreeSet::new();
    let mut rows = Vec::with_capacity(layers.len());
    let mut tensors = BTreeMap::new();
    for layer in layers {
        let key = layer["name"].as_str().ok_or("Missing tensor name")?;
        if !seen.insert(key) {
            return Err("Duplicate tensor name");
        }
        let shape = dims(&layer["shape"])?;
        let count = shape.iter().copied().try_fold(1, mul)?;
        if count > MAX_EXACT {
            return Err("Oversized tensor shape");
        }
        let mut row =
            json!({"name":key,"shape":shape,"params":count,"dtype":layer["dtype"],"path":name});
        for key in ["storage", "stride", "storage_offset"] {
            if let Some(value) = layer.get(key) {
                row[key] = value.clone();
            }
        }
        let tensor = storage
            .as_ref()
            .map_err(|e| *e)
            .and_then(|s| layout(layer, shape, count, s, size, allow_external));
        match tensor {
            Ok(tensor) => {
                tensors.insert(key.to_owned(), tensor);
            }
            Err(message) => row["reason"] = json!(message),
        }
        rows.push(row);
    }
    Ok(Checkpoint {
        name: name.to_owned(),
        layers: rows,
        tensors,
    })
}

pub fn open(name: &str, size: u64, read: &mut Reader<'_>) -> Result<Checkpoint> {
    let report = probe(name, size, read);
    let structure = &report["structure"];
    match structure["format"].as_str() {
        Some("safetensors" | "gguf" | "onnx" | "torch" | "torch-legacy" | "torch-export") => {}
        _ => return Err("Choose a supported tensor checkpoint"),
    }
    if structure["metadata_complete"] == false {
        return Err("Incomplete checkpoint metadata");
    }
    resolve(name, size, structure, false, read)
}

pub fn from_metadata(
    name: &str,
    size: u64,
    metadata: &str,
    allow_external: bool,
    read: &mut Reader<'_>,
) -> Result<(String, BTreeMap<String, Tensor>)> {
    if metadata.len() > 8 << 20 {
        return Err("Oversized model metadata");
    }
    let info = serde_json::from_str(metadata).map_err(|_| "Invalid model metadata")?;
    let plan = resolve(name, size, &info, allow_external, read)?;
    Ok((Value::Array(plan.layers).to_string(), plan.tensors))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(stride: [u64; 2], offset: u64) -> Value {
        json!({"dtype":"U8","shape":[2,3],"stride":stride,"storage":"0","storage_elements":7,"storage_offset":offset})
    }

    #[test]
    fn strided_chunks_share_a_bounded_span() {
        let storage = BTreeMap::from([("0".into(), (100, 7))]);
        let tensor = layout(&view([1, 2], 1), vec![2, 3], 6, &storage, 107, false).unwrap();
        let mut calls = 0;
        let mut read = |offset, length| {
            assert_eq!((offset, length), (101, 6));
            calls += 1;
            Some(vec![0, 1, 2, 3, 4, 5])
        };
        let mut cache = Vec::new();
        assert_eq!(tensor.cost(true), (6, 1));
        assert_eq!(
            tensor.chunk(0, 3, &mut cache, &mut read).unwrap(),
            [0., 2., 4.]
        );
        assert_eq!(
            tensor.chunk(3, 3, &mut cache, &mut read).unwrap(),
            [1., 3., 5.]
        );
        assert_eq!(calls, 1);
        assert!(tensor.range(6, 1).is_err());
        assert!(tensor.range(u64::MAX, 0).is_err());
        assert!(tensor.gather(&[], 0, 1).is_err());
    }

    #[test]
    fn stride_overlap_and_storage_overflow_are_not_read() {
        let storage = BTreeMap::from([("0".into(), (100, 7))]);
        for row in [
            view([0, 2], 0),
            view([1, 1], 1),
            view([1, 2], 2),
            view([3, 1], u64::MAX),
        ] {
            assert!(layout(&row, vec![2, 3], 6, &storage, 107, false).is_err());
        }
    }

    #[test]
    fn external_onnx_needs_a_folder_and_checked_arithmetic() {
        let mut row = json!({"shape":[1],"dtype":"float32","external":{"location":"data.bin","offset":"1","length":"4"}});
        let storage = Storage::new();
        assert!(layout(&row, vec![1], 1, &storage, 0, false).is_err());
        assert!(layout(&row, vec![1], 1, &storage, 0, true).is_ok());
        row["external"]["offset"] = json!(u64::MAX.to_string());
        assert!(layout(&row, vec![1], 1, &storage, 0, true).is_err());
        row["external"] = json!({"location":"../traversal"});
        assert!(layout(&row, vec![1], 1, &storage, 0, true).is_err());
    }

    #[test]
    fn bad_legacy_storage_counts_are_not_values() {
        let info = json!({"legacy":true,"metadata_complete":true,"storage_order":["a"],"payload":4,"layers":[
            {"name":"weight","dtype":"F32","storage":"a","shape":[1],"storage_elements":1,"storage_offset":0,"stride":[1]}
        ]});
        let plan = resolve("input.bin", 16, &info, false, &mut |offset, length| {
            assert_eq!((offset, length), (4, 8));
            Some(u64::MAX.to_le_bytes().to_vec())
        })
        .unwrap();
        assert!(plan.tensors.is_empty());
        assert_eq!(plan.layers[0]["reason"], "Torch storage size mismatch");
    }
}
