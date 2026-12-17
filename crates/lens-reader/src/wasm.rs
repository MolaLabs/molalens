// Buffers live for one worker invocation. Only the host reads files.
use super::*;
use std::cell::RefCell;
#[link(wasm_import_module = "lens")]
extern "C" {
    fn read(index: u32, offset: u64, len: u32, destination: *mut u8) -> u32;
}
thread_local! {
    static INPUT:RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};
    static OUTPUT:RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};
}

#[no_mangle]
pub extern "C" fn prepare(size: u32) -> *mut u8 {
    if size > 4 * 1024 * 1024 {
        return std::ptr::null_mut();
    }
    INPUT.with_borrow_mut(|v| {
        v.resize(size as usize, 0);
        v.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn inspect() -> *const u8 {
    let files = INPUT.with_borrow(|v| serde_json::from_slice::<Vec<(String, u64)>>(v));
    send(
        files
            .map(|files| inspect_files(&files, &mut bytes))
            .map_err(|_| "Invalid inventory"),
    )
}
#[no_mangle]
pub extern "C" fn result_size() -> u32 {
    OUTPUT.with_borrow(|v| v.len() as u32)
}

// Value reads are opt-in. The preflight entry point never calls these exports.
fn bytes(index: usize, offset: u64, len: usize) -> Option<Vec<u8>> {
    if len > MAX_BYTES as usize {
        return None;
    }
    let mut buffer = vec![0; len];
    let actual = unsafe { read(index as u32, offset, len as u32, buffer.as_mut_ptr()) };
    (actual as usize == len).then_some(buffer)
}

fn send(report: Result<Value>) -> *const u8 {
    let report = report.unwrap_or_else(|e| json!({"error":e}));
    OUTPUT.with_borrow_mut(|v| {
        *v = report.to_string().into_bytes();
        v.as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn compatibility() -> *const u8 {
    send(INPUT.with_borrow(|v| compatibility::compare(v)))
}

type Files = Vec<(String, u64)>;
fn files(n: usize) -> Result<Files> {
    INPUT
        .with_borrow(|v| serde_json::from_slice::<Files>(v))
        .ok()
        .filter(|v| v.len() == n && v.iter().all(|(p, _)| p.len() <= 4096 && safe_path(p)))
        .ok_or("Invalid selection")
}
struct Layer {
    offset: u64,
    width: usize,
    dtype: String,
    count: u64,
}

impl Layer {
    fn chunk(&self, index: usize, start: u64, n: usize) -> Result<Vec<f64>> {
        let at = start
            .checked_mul(self.width as u64)
            .and_then(|n| self.offset.checked_add(n))
            .ok_or("Invalid tensor offset")?;
        let data = bytes(index, at, n * self.width).ok_or("Truncated tensor storage")?;
        metrics::decode(&self.dtype, &data)
    }
}

struct Checkpoint {
    name: String,
    layers: Vec<Value>,
    tensors: std::collections::BTreeMap<String, Layer>,
}

impl Checkpoint {
    fn open(index: usize, file: &(String, u64)) -> Result<Self> {
        let name = file
            .0
            .rsplit('/')
            .next()
            .ok_or("Missing file name")?
            .to_owned();
        let mut report = probe(&name, file.1, &mut |offset, n| bytes(index, offset, n));
        if report["structure"]["format"] != "safetensors" {
            return Err("Select a safetensors checkpoint for browser value reads");
        }
        let mut layers = report["structure"]["layers"]
            .take()
            .as_array()
            .cloned()
            .ok_or("Missing tensors")?;
        let mut tensors = std::collections::BTreeMap::new();
        for row in &mut layers {
            let key = row["name"].as_str().ok_or("No layer name")?.to_owned();
            let dtype = row["dtype"].as_str().ok_or("Missing dtype")?.to_owned();
            let offset = row["offset"].as_u64().ok_or("No offset")?;
            let count = row["shape"]
                .as_array()
                .ok_or("No shape")?
                .iter()
                .try_fold(1u64, |n, v| n.checked_mul(v.as_u64()?))
                .filter(|n| *n < (1 << 53))
                .ok_or("Invalid tensor size")?;
            let fields = row.as_object_mut().ok_or("Invalid layer")?;
            fields.remove("offset");
            fields.remove("length");
            row["path"] = json!(name);
            row["params"] = json!(count);
            if let Ok(width) = metrics::width(&dtype) {
                tensors.insert(
                    key,
                    Layer {
                        offset,
                        width,
                        count,
                        dtype,
                    },
                );
            } else {
                row["reason"] = json!("Unsupported numeric encoding");
            }
        }
        Ok(Self {
            name,
            layers,
            tensors,
        })
    }
}

fn statistics(seed: u64) -> Result<Value> {
    let files = files(1)?;
    let mut model = Checkpoint::open(0, &files[0])?;
    let mut remaining = 48 * 1024 * 1024u64;
    let mut requests = 2048u64;
    for (i, row) in model.layers.iter_mut().enumerate() {
        let name = row["name"].as_str().ok_or("Missing layer name")?;
        if let Some(tensor) = model.tensors.get(name) {
            let (count, reads) = metrics::cost(tensor.count, false);
            let cost = count * tensor.width as u64;
            if i >= 512 || cost > remaining || reads > requests {
                row["reason"] = json!("Tensor sample exceeds the remaining read budget");
                continue;
            }
            requests -= reads;
            remaining -= cost;
            let mut stats = metrics::Stats::new(seed);
            for (at, n) in metrics::ranges(tensor.count, false, seed) {
                stats.ingest(&tensor.chunk(0, at, n)?)?;
            }
            row["stats"] = stats.result(tensor.count);
        }
    }
    Ok(json!({"layers":model.layers,"value_bytes":48*1024*1024-remaining,"reads":2048-requests}))
}
#[no_mangle]
pub extern "C" fn measure(seed: u64) -> *const u8 {
    send(statistics(seed))
}

fn difference() -> Result<Value> {
    let files = files(2)?;
    let a = Checkpoint::open(0, &files[0])?;
    let b = Checkpoint::open(1, &files[1])?;
    let mut rows = metrics::align(&a.layers, &b.layers)?;
    let mut remaining = 48 * 1024 * 1024u64;
    let mut requests = 2048u64;
    for row in &mut rows {
        if row["status"] != "aligned" {
            continue;
        }
        let name = row["name"].as_str().ok_or("Missing layer name")?;
        let (Some(x), Some(y)) = (a.tensors.get(name), b.tensors.get(name)) else {
            continue;
        };
        let cost = x.count * (x.width + y.width) as u64;
        let reads = metrics::cost(x.count, true).1 * 2;
        if cost > remaining || reads > requests {
            row["status"] = json!("unknown");
            row["reason"] =
                json!("Full comparison exceeds browser read budget. Use lens diff locally.");
            continue;
        }
        remaining -= cost;
        requests -= reads;
        let mut distance = metrics::Distance::default();
        for (start, n) in metrics::ranges(x.count, true, 0) {
            distance.pair(&x.chunk(0, start, n)?, &y.chunk(1, start, n)?)?;
        }
        let result = distance.result(x.count);
        row.as_object_mut()
            .ok_or("Invalid row")?
            .extend(result.as_object().ok_or("Invalid distance")?.clone());
    }
    Ok(metrics::finish(&a.name, &b.name, rows))
}
#[no_mangle]
pub extern "C" fn diff() -> *const u8 {
    send(difference())
}
