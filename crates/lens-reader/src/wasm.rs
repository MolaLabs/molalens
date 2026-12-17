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
fn checkpoint(index: usize, file: &(String, u64)) -> Result<checkpoint::Checkpoint> {
    let name = file.0.rsplit('/').next().ok_or("Missing file name")?;
    checkpoint::open(name, file.1, &mut |offset, n| bytes(index, offset, n))
}

fn statistics(seed: u64) -> Result<Value> {
    let files = files(1)?;
    let mut model = checkpoint(0, &files[0])?;
    let mut remaining = 48 * 1024 * 1024u64;
    let mut requests = 2048u64;
    for (i, row) in model.layers.iter_mut().enumerate() {
        let name = row["name"].as_str().ok_or("Missing layer name")?;
        if let Some(tensor) = model.tensors.get(name) {
            let (cost, reads) = tensor.cost(false);
            if i >= 512 || cost > remaining || reads > requests {
                row["reason"] = json!("Tensor sample exceeds the remaining read budget");
                continue;
            }
            requests -= reads;
            remaining -= cost;
            let mut stats = metrics::Stats::new(seed);
            let mut cache = Vec::new();
            for (at, n) in metrics::ranges(tensor.count, false, seed) {
                stats.ingest(
                    &tensor.chunk(at, n, &mut cache, &mut |offset, len| bytes(0, offset, len))?,
                )?;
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
    let a = checkpoint(0, &files[0])?;
    let b = checkpoint(1, &files[1])?;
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
        let (left, first) = x.cost(true);
        let (right, second) = y.cost(true);
        let cost = left + right;
        let reads = first + second;
        if cost > remaining || reads > requests {
            row["status"] = json!("unknown");
            row["reason"] =
                json!("Full comparison exceeds browser read budget. Use lens diff locally.");
            continue;
        }
        remaining -= cost;
        requests -= reads;
        let mut distance = metrics::Distance::default();
        let (mut l, mut r) = (Vec::new(), Vec::new());
        for (start, n) in metrics::ranges(x.count, true, 0) {
            distance.pair(
                &x.chunk(start, n, &mut l, &mut |offset, len| bytes(0, offset, len))?,
                &y.chunk(start, n, &mut r, &mut |offset, len| bytes(1, offset, len))?,
            )?;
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
