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
    let report = match files {
        Ok(files) => inspect_files(&files, &mut |i, offset, len| {
            let mut bytes = vec![0; len];
            // The import receives a writable slice and cannot retain it after return.
            let n = unsafe { read(i as u32, offset, len as u32, bytes.as_mut_ptr()) };
            (n as usize == len).then_some(bytes)
        }),
        Err(_) => json!({"error":"Invalid inventory"}),
    };
    OUTPUT.with_borrow_mut(|v| {
        *v = report.to_string().into_bytes();
        v.as_ptr()
    })
}
#[no_mangle]
pub extern "C" fn result_size() -> u32 {
    OUTPUT.with_borrow(|v| v.len() as u32)
}
