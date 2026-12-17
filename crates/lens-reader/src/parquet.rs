// Parquet FileMetaData uses Thrift compact encoding. Stop before column chunks.
use super::*;

struct Compact<'a> {
    bytes: &'a [u8],
    work: usize,
}

impl<'a> Compact<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        self.work = self.work.checked_sub(1).ok_or("Too many footer fields")?;
        let (a, b) = self.bytes.split_at_checked(n).ok_or("Truncated footer")?;
        self.bytes = b;
        Ok(a)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn var(&mut self) -> Result<u64> {
        let mut v = 0;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            if shift == 63 && b > 1 {
                return Err("Invalid varint");
            }
            v |= u64::from(b & 127) << shift;
            if b < 128 {
                return Ok(v);
            }
        }
        Err("Invalid varint")
    }
    fn int(&mut self) -> Result<i64> {
        let v = self.var()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }
    fn field(&mut self, id: &mut i64) -> Result<u8> {
        let header = self.byte()?;
        if header == 0 {
            return Ok(0);
        }
        let delta = header >> 4;
        *id = if delta == 0 {
            self.int()?
        } else {
            id.checked_add(delta.into()).ok_or("Invalid field")?
        };
        Ok(header & 15)
    }
    fn list(&mut self) -> Result<(u8, u64)> {
        let h = self.byte()?;
        Ok((
            h & 15,
            if h >> 4 == 15 {
                self.var()?
            } else {
                (h >> 4).into()
            },
        ))
    }
    fn skip(&mut self, t: u8, depth: u8) -> Result<()> {
        if depth > 20 {
            return Err("Footer nested too deeply");
        }
        self.work = self.work.checked_sub(1).ok_or("Too many footer fields")?;
        match t {
            1 | 2 => (),
            3 => {
                self.take(1)?;
            }
            4..=6 => {
                self.var()?;
            }
            7 => {
                self.take(8)?;
            }
            8 => {
                let n = self.var()?.try_into().map_err(|_| "Invalid length")?;
                self.take(n)?;
            }
            9 | 10 => {
                let (kind, n) = self.list()?;
                for _ in 0..n {
                    self.skip(kind, depth + 1)?;
                }
            }
            11 => {
                let n = self.var()?;
                if n > 0 {
                    let k = self.byte()?;
                    for _ in 0..n {
                        self.skip(k >> 4, depth + 1)?;
                        self.skip(k & 15, depth + 1)?;
                    }
                }
            }
            12 => {
                let mut id = 0;
                loop {
                    let k = self.field(&mut id)?;
                    if k == 0 {
                        break;
                    }
                    self.skip(k, depth + 1)?;
                }
            }
            _ => return Err("Unknown footer encoding"),
        }
        Ok(())
    }
    fn schema(&mut self) -> Result<Vec<Value>> {
        let (kind, n) = self.list()?;
        if kind != 12 || !(1..=8193).contains(&n) {
            return Err("Invalid or oversized Parquet schema");
        }
        let mut fields = vec![];
        let mut parents: Vec<u64> = vec![];
        let mut names = std::collections::BTreeSet::new();
        for i in 0..n {
            while parents.last() == Some(&0) {
                parents.pop();
            }
            if i > 0 {
                *parents.last_mut().ok_or("Excess Parquet schema elements")? -= 1;
            }
            let mut id = 0;
            let mut dtype = None;
            let mut children = 0;
            let mut converted = None;
            let mut name = None;
            loop {
                match (self.field(&mut id)?, id) {
                    (0, _) => break,
                    (5, 1) => dtype = Some(self.int()?),
                    (5, 5) => {
                        children =
                            u64::try_from(self.int()?).map_err(|_| "Invalid Parquet child count")?
                    }
                    (5, 6) => converted = Some(self.int()?),
                    (8, 4) => {
                        let len = self.var()?;
                        if len > 1024 {
                            return Err("Column name too long");
                        }
                        name = Some(
                            std::str::from_utf8(self.take(len as usize)?)
                                .map_err(|_| "Invalid column name")?,
                        );
                    }
                    (t, _) => self.skip(t, 0)?,
                }
            }
            if children > n || parents.len() > 64 || (children != 0 && dtype.is_some()) {
                return Err("Invalid Parquet schema tree");
            }
            if parents.len() == 1 {
                let name = name.ok_or("Missing column name")?;
                if !names.insert(name.to_owned()) {
                    return Err("Duplicate Parquet columns");
                }
                let physical = dtype
                    .and_then(|v| {
                        [
                            "bool", "int32", "int64", "int96", "float32", "float64", "bytes",
                            "fixed",
                        ]
                        .get(v as usize)
                        .copied()
                    })
                    .unwrap_or("group");
                let t = match (physical, converted) {
                    ("group", Some(3)) => "list",
                    ("group", Some(1)) => "map",
                    ("bytes", Some(0)) => "string",
                    _ => physical,
                };
                fields.push(json!({"name":name,"type":t}));
            }
            if children > 0 {
                parents.push(children);
            }
        }
        if parents.iter().any(|&left| left != 0) {
            return Err("Incomplete Parquet schema tree");
        }
        Ok(fields)
    }
}

pub fn metadata(bytes: &[u8]) -> Result<Value> {
    let mut c = Compact {
        bytes,
        work: 200_000,
    };
    let mut id = 0;
    let mut fields = None;
    let mut rows = None;
    loop {
        match (c.field(&mut id)?, id) {
            (0, _) => return Err("Missing Parquet row groups"),
            (9, 2) => fields = Some(c.schema()?),
            (6, 3) => rows = u64::try_from(c.int()?).ok(),
            (9, 4) => {
                let (t, n) = c.list()?;
                if t != 12 || n > bytes.len() as u64 {
                    return Err("Invalid row groups");
                }
                return Ok(
                    json!({"fields":fields.ok_or("Missing schema")?,"rows":rows.ok_or("Invalid row count")?,"row_groups":n}),
                );
            }
            (k, _) => c.skip(k, 0)?,
        }
    }
}
