use super::*;

struct Header<'a> {
    bytes: &'a [u8],
    work: usize,
}
impl<'a> Header<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        self.work = self
            .work
            .checked_sub(1)
            .ok_or("GGUF metadata exceeds work limit")?;
        let (a, b) = self
            .bytes
            .split_at_checked(n)
            .ok_or("GGUF header incomplete. Increase the probe budget.")?;
        self.bytes = b;
        Ok(a)
    }
    fn int(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn long(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<&'a str> {
        let len = self.long()?;
        if len > 65536 {
            return Err("GGUF string too long");
        }
        std::str::from_utf8(self.take(len as usize)?).map_err(|_| "Invalid GGUF text")
    }
    fn skip(&mut self, t: u32, depth: u8) -> Result<()> {
        if depth > 4 {
            return Err("Nested GGUF arrays");
        }
        match t {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4..=6 => {
                self.take(4)?;
            }
            8 => {
                self.string()?;
            }
            9 => {
                let k = self.int()?;
                for _ in 0..self.long()? {
                    self.skip(k, depth + 1)?;
                }
            }
            10..=12 => {
                self.take(8)?;
            }
            _ => return Err("Unknown GGUF metadata type"),
        }
        Ok(())
    }
}
pub fn inspect(bytes: &[u8], size: u64) -> Result<Value> {
    let mut h = Header {
        bytes: &bytes[4..],
        work: 300_000,
    };
    let version = h.int()?;
    if !(2..=3).contains(&version) {
        return Err("Unsupported GGUF version");
    }
    let count = h.long()?;
    let props = h.long()?;
    if count > 4096 || props > 8192 {
        return Err("Oversized GGUF header");
    }
    let mut align = 32;
    let mut arch = None;
    for _ in 0..props {
        let key = h.string()?;
        let t = h.int()?;
        match (key, t) {
            ("general.alignment", 4) => align = h.int()? as u64,
            ("general.architecture", 8) => arch = Some(h.string()?),
            _ => h.skip(t, 0)?,
        }
    }
    if !align.is_power_of_two() || align > 65536 {
        return Err("Invalid GGUF alignment");
    }
    let mut layers = vec![];
    for _ in 0..count {
        let name = h.string()?;
        let rank = h.int()?;
        if rank > 8 || name.len() > 1024 {
            return Err("Invalid GGUF tensor");
        }
        let mut shape = (0..rank).map(|_| h.long()).collect::<Result<Vec<_>>>()?;
        shape.reverse();
        let t = h.int()?;
        let dtype = match t {
            0 => "F32",
            1 => "F16",
            30 => "BF16",
            _ => "quantized",
        };
        let offset = h.long()?;
        if offset % align != 0 {
            return Err("Misaligned tensor");
        }
        layers.push(json!({"name":name,"shape":shape,"dtype":dtype,"encoding":t,"offset":offset}));
    }
    let base = ((bytes.len() - h.bytes.len()) as u64).next_multiple_of(align);
    for layer in &mut layers {
        let start = base
            .checked_add(layer["offset"].as_u64().unwrap())
            .ok_or("Invalid offset")?;
        let length = tensor_size(layer)?;
        if start > size || length.is_some_and(|n| n > size - start) {
            return Err("GGUF tensor exceeds file size");
        }
        layer["offset"] = json!(start);
        layer["length"] = json!(length);
    }
    Ok(json!({"version":version,"architecture":arch,"layers":layers}))
}
