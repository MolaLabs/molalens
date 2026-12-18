// Abstract values only. REDUCE records a description and never invokes its callable.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Default)]
enum Item<'a> {
    Text(&'a str),
    Number(u64),
    Global(&'a str, &'a str),
    Storage(&'a str, &'a str, u64),
    Dims([u64; 16], usize),
    Module,
    Dict,
    Mark,
    #[default]
    Other,
}

struct Code<'a>(&'a [u8]);
impl<'a> Code<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n).ok_or("Truncated pickle")?;
        self.0 = b;
        Ok(a)
    }
    fn num(&mut self, n: usize) -> Result<u64> {
        let mut b = [0; 8];
        b[..n].copy_from_slice(self.take(n)?);
        Ok(u64::from_le_bytes(b))
    }
    fn string(&mut self, n: usize) -> Result<&'a str> {
        if n > 1024 {
            return Err("Pickle name too long");
        }
        std::str::from_utf8(self.take(n)?).map_err(|_| "Invalid pickle text")
    }
    fn line(&mut self) -> Result<&'a str> {
        let n = self
            .0
            .iter()
            .position(|b| *b == 10)
            .ok_or("Incomplete pickle line")?;
        let text = self.string(n)?;
        self.take(1)?;
        Ok(text)
    }
}

// TorchScript nests state dictionaries under their module attribute names.
fn tensor_name(stack: &[Item], leaf: &str) -> Result<String> {
    use Item::*;
    let mut name = String::new();
    for frame in stack.windows(3) {
        if let [Text(attr), Module, Dict] = frame {
            if name.len() + attr.len() + 1 + leaf.len() > 1024 {
                return Err("Pickle name too long");
            }
            name.push_str(attr);
            name.push('.');
        }
    }
    name.push_str(leaf);
    Ok(name)
}

fn tensor(items: &[Item], name: &str) -> Option<Value> {
    use Item::*;
    if let [Storage(dtype, key, size), Number(offset), Dims(shape, n), Dims(stride, m), ..] = items
    {
        let dtype = match *dtype {
            "FloatStorage" => "F32",
            "HalfStorage" => "F16",
            "DoubleStorage" => "F64",
            "BFloat16Storage" => "BF16",
            "LongStorage" => "I64",
            "IntStorage" => "I32",
            "ByteStorage" => "U8",
            other => other,
        };
        return Some(
            json!({"name":name,"storage":key,"storage_elements":size,"dtype":dtype,"storage_offset":offset,"shape":&shape[..*n],"stride":&stride[..*m]}),
        );
    }
    None
}

pub fn inspect(bytes: &[u8]) -> Result<Value> {
    use Item::*;
    let legacy = bytes.starts_with(&[128, 2, 138, 10, 108, 252, 156, 70]);
    let mut code = Code(bytes);
    let mut stack = Vec::new();
    let mut memo = BTreeMap::new();
    let mut classes = BTreeSet::new();
    let mut steps = vec![];
    let mut layers = vec![];
    let mut keys = vec![];
    let mut stage = 0;
    let mut unsupported = None;
    let mut in_steps = false;
    let mut marks = vec![];
    let mut finished = false;
    for _ in 0..100_000 {
        if stack.len() > 8192
            || marks.len() > 64
            || classes.len() > 512
            || layers.len() > 2048
            || keys.len() > 2048
            || steps.len() > 256
        {
            return Err("Pickle metadata exceeds limits");
        }
        let op = code.take(1)?[0];
        let mut value = Other;
        match op {
            128 => {
                code.take(1)?;
                continue;
            }
            149 => {
                code.take(8)?;
                continue;
            }
            b'.' => {
                stage += 1;
                if !legacy || stage == 5 {
                    finished = true;
                    break;
                }
                stack.clear();
                memo.clear();
                marks.clear();
                continue;
            }
            b'(' => {
                marks.push(stack.len());
                value = Mark
            }
            b'X' | 140 | 141 | b'U' => {
                let n = code.num(match op {
                    b'X' => 4,
                    141 => 8,
                    _ => 1,
                })?;
                let s = code.string(n.try_into().map_err(|_| "Invalid length")?)?;
                if s == "steps" {
                    in_steps = true
                }
                if stage == 4 {
                    keys.push(s)
                }
                value = Text(s)
            }
            b'c' => value = Global(code.line()?, code.line()?),
            147 => {
                if let (Some(Text(name)), Some(Text(module))) = (stack.pop(), stack.pop()) {
                    value = Global(module, name)
                }
            }
            b'K' | b'M' | b'J' => {
                value = Number(code.num(match op {
                    b'K' => 1,
                    b'M' => 2,
                    _ => 4,
                })?)
            }
            b'q' | b'r' | 148 => {
                let index = match op {
                    148 => memo.len() as u64,
                    b'q' => code.num(1)?,
                    _ => code.num(4)?,
                };
                memo.insert(index, stack.last().copied().unwrap_or_default());
                continue;
            }
            b'h' | b'j' => {
                value = *memo
                    .get(&code.num(if op == b'h' { 1 } else { 4 })?)
                    .ok_or("Unknown memo item")?
            }
            b't' | 133..=135 | b'u' | b'e' | b'l' | b'd' | 144 => {
                let start = if (133..=135).contains(&op) {
                    stack
                        .len()
                        .checked_sub((op - 132) as usize)
                        .ok_or("Invalid tuple")?
                } else {
                    marks.pop().ok_or("Missing mark")?
                };
                let items = stack.get(start..).ok_or("Invalid mark")?;
                let items = if matches!(items.first(), Some(Mark)) {
                    &items[1..]
                } else {
                    items
                };
                if matches!(op, b't' | 133..=135) {
                    if let [Text("storage"), Global("torch", dtype), Text(key), _, Number(size), ..] =
                        items
                    {
                        value = Storage(dtype, key, *size);
                    } else if items.len() <= 16 && items.iter().all(|i| matches!(i, Number(_))) {
                        let mut dims = [0; 16];
                        for (i, item) in items.iter().enumerate() {
                            if let Number(n) = item {
                                dims[i] = *n
                            }
                        }
                        value = Dims(dims, items.len())
                    } else if in_steps && items.len() == 2 {
                        if let Text(s) = items[0] {
                            steps.push(s)
                        }
                    }
                    if let Some([Text(name), Global("torch._utils", func)]) =
                        stack.get(start.saturating_sub(2)..start)
                    {
                        if func.starts_with("_rebuild_tensor") {
                            let name = tensor_name(&stack[..start - 2], name)?;
                            if let Some(layer) = tensor(items, &name) {
                                layers.push(layer)
                            }
                        }
                    }
                }
                stack.truncate(start);
                if matches!(op, b'u' | b'e' | 144) {
                    if op == b'e' {
                        in_steps = false
                    }
                    continue;
                }
            }
            b'Q' => continue,
            b'}' => value = Dict,
            b'R' | 129 => {
                stack.pop();
                if let Some(Global(module, _)) = stack.pop() {
                    if op == 129 && (module == "__torch__" || module.starts_with("__torch__.")) {
                        value = Module;
                    }
                }
            }
            b'b' => {
                stack.pop();
                if let Some(module @ Module) = stack.last_mut() {
                    *module = Other;
                }
                continue;
            }
            b'a' | b'0' => {
                stack.pop();
                continue;
            }
            b's' => {
                stack.pop();
                stack.pop();
                continue;
            }
            b'G' => {
                code.take(8)?;
            }
            b'C' | 138 | b'B' | 139 | 142 | 150 => {
                let len = code.num(match op {
                    b'C' | 138 => 1,
                    142 | 150 => 8,
                    _ => 4,
                })?;
                code.take(len.try_into().map_err(|_| "Invalid length")?)?;
            }
            b'S' | b'V' | b'I' | b'F' | b'L' => {
                code.line()?;
            }
            b'N' | b']' | b')' | 136 | 137 | 143 => (),
            _ => {
                unsupported = Some(op);
                break;
            }
        }
        if let Global(module, name) = value {
            classes.insert(format!("{module}.{name}"));
        }
        stack.push(value)
    }
    Ok(
        json!({"safe_mode":true,"legacy":legacy,"classes":classes,"steps":steps,"layers":layers,
    "storage_order":keys,"payload":bytes.len()-code.0.len(),"unsupported_opcode":unsupported,"metadata_complete":finished}),
    )
}
