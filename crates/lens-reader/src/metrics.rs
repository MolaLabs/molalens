//! Streaming model statistics shared by native and browser inspections.
//! ```
//! let mut stats = lens_reader::metrics::Stats::new(42);
//! stats.ingest(&[0., 2., 4.]).unwrap();
//! assert_eq!(stats.result(3)["p50"], 2.0);
//! ```
use crate::Result;
use mola_data::Column;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const CHUNK: u64 = 65_536;
const SAMPLE: u64 = 16_384;
const BLOCKS: u64 = 16;

pub fn width(dtype: &str) -> Result<usize> {
    match dtype {
        "F64" | "float64" | "I64" | "int64" | "U64" | "uint64" => Ok(8),
        "F32" | "float32" | "I32" | "int32" | "U32" | "uint32" => Ok(4),
        "F16" | "float16" | "BF16" | "bfloat16" | "I16" | "int16" | "U16" | "uint16" => Ok(2),
        "I8" | "int8" | "U8" | "uint8" | "BOOL" | "bool" => Ok(1),
        _ => Err("Unsupported numeric encoding"),
    }
}

fn half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1. } else { -1. };
    let fraction = bits & 1023;
    let exponent = (bits >> 10) & 31;
    sign * match exponent {
        0 => f64::from(fraction) / 16_777_216.,
        31 if fraction == 0 => f64::INFINITY,
        31 => f64::NAN,
        _ => f64::from(f32::from_bits(
            ((u32::from(exponent) + 112) << 23) | (u32::from(fraction) << 13),
        )),
    }
}

pub fn decode(dtype: &str, bytes: &[u8]) -> Result<Vec<f64>> {
    let size = width(dtype)?;
    if !bytes.len().is_multiple_of(size) || bytes.len() / size > CHUNK as usize {
        return Err("Invalid or oversized tensor chunk");
    }
    macro_rules! read {
        ($ty:ty) => {
            bytes
                .chunks_exact(size)
                .map(|b| <$ty>::from_le_bytes(b.try_into().unwrap()))
        };
    }
    macro_rules! numbers {
        ($ty:ty) => {
            read!($ty).map(|x| x as f64).collect()
        };
    }
    Ok(match dtype {
        "F64" | "float64" => read!(f64).collect(),
        "F32" | "float32" => numbers!(f32),
        "F16" | "float16" => read!(u16).map(half).collect(),
        "BF16" | "bfloat16" => read!(u16)
            .map(|v| f64::from(f32::from_bits(u32::from(v) << 16)))
            .collect(),
        "I64" | "int64" => numbers!(i64),
        "I32" | "int32" => numbers!(i32),
        "I16" | "int16" => numbers!(i16),
        "I8" | "int8" => numbers!(i8),
        "U64" | "uint64" => numbers!(u64),
        "U32" | "uint32" => numbers!(u32),
        "U16" | "uint16" => numbers!(u16),
        "U8" | "uint8" => numbers!(u8),
        "BOOL" | "bool" => bytes.iter().map(|&v| f64::from(v != 0)).collect(),
        _ => return Err("Unsupported numeric encoding"),
    })
}

// Match random.Random(seed).randint on the original Python inspector's unsigned seeds.
struct Random {
    state: [u32; 624],
    index: usize,
}

impl Random {
    fn new(seed: u64) -> Self {
        let mut state = [0_u32; 624];
        state[0] = 19650218;
        for i in 1..624 {
            let v = state[i - 1];
            state[i] = (v ^ (v >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
        let words = [seed as u32, (seed >> 32) as u32];
        let mut i = 1;
        for step in 0..1247 {
            let v = state[i - 1];
            let j = if words[1] == 0 { 0 } else { step % 2 };
            state[i] = if step < 624 {
                (state[i] ^ (v ^ (v >> 30)).wrapping_mul(1664525))
                    .wrapping_add(words[j])
                    .wrapping_add(j as u32)
            } else {
                (state[i] ^ (v ^ (v >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32)
            };
            i += 1;
            if i == 624 {
                state[0] = state[623];
                i = 1;
            }
        }
        state[0] = 1 << 31;
        Self { state, index: 624 }
    }

    fn next_word(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let x = self.state[i] & 0x80000000 | self.state[(i + 1) % 624] & 0x7fffffff;
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (x >> 1)
                    ^ if x & 1 == 0 { 0 } else { 0x9908b0df };
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    }

    fn below(&mut self, n: u64) -> u64 {
        let bits = 64 - n.leading_zeros();
        loop {
            let lo = u64::from(self.next_word());
            let x = if bits <= 32 {
                lo >> (32 - bits)
            } else {
                lo | (u64::from(self.next_word() >> (64 - bits)) << 32)
            };
            if x < n {
                return x;
            }
        }
    }
}

pub fn cost(count: u64, full: bool) -> (u64, u64) {
    if full || count <= SAMPLE {
        (count, count.div_ceil(CHUNK))
    } else {
        (SAMPLE, BLOCKS)
    }
}

pub fn ranges(count: u64, full: bool, seed: u64) -> impl Iterator<Item = (u64, usize)> {
    let mut random = (!full && count > SAMPLE).then(|| Random::new(seed));
    let boundary = move |i| count / BLOCKS * i + (count % BLOCKS) * i / BLOCKS;
    (0..cost(count, full).1).map(move |i| {
        if let Some(rng) = &mut random {
            let size = SAMPLE / BLOCKS;
            let start = boundary(i);
            let choices = boundary(i + 1) - start - size + 1;
            (start + rng.below(choices), size as usize)
        } else {
            let start = i * CHUNK;
            (start, (count - start).min(CHUNK) as usize)
        }
    })
}

fn coverage(method: &str, processed: u64, total: u64) -> Value {
    json!({"method":method, "processed":processed, "total":total,"complete":processed == total})
}

pub(crate) fn percentile(sample: &[f64], fraction: f64) -> f64 {
    let position = (sample.len() - 1) as f64 * fraction;
    let (a, b) = (
        sample[position.floor() as usize],
        sample[position.ceil() as usize],
    );
    let t = position.fract();
    if !(b - a).is_finite() {
        a * (1. - t) + b * t
    } else if t < 0.5 {
        a + (b - a) * t
    } else {
        b - (b - a) * (1. - t)
    }
}

fn histogram(sample: &[f64]) -> Value {
    let (lo, hi) = (sample[0], sample[sample.len() - 1]);
    if lo == hi {
        return json!({"counts":[sample.len()], "edges":[lo,hi]});
    }
    let edges: Vec<_> = (0..=32)
        .map(|i| {
            let t = f64::from(i) / 32.;
            lo * (1. - t) + hi * t
        })
        .collect();
    let mut counts = [0_u64; 32];
    for x in sample {
        let index = edges[1..32].partition_point(|edge| edge <= x);
        counts[index] += 1;
    }
    json!({"counts":counts,"edges":edges})
}

pub struct Stats(Column);

impl Stats {
    pub fn new(seed: u64) -> Self {
        Self(Column::new(SAMPLE as usize, seed))
    }

    pub fn ingest(&mut self, values: &[f64]) -> Result<()> {
        if values.len() > CHUNK as usize {
            return Err("Oversized tensor chunk");
        }
        self.0.ingest(values);
        Ok(())
    }

    pub fn result(&self, total: u64) -> Value {
        let (finite, zeros, nan, inf, moments) = self.0.moments().result();
        let processed = finite + nan + inf;
        let method = if processed == total {
            "all values"
        } else {
            "seeded blocks across tensor"
        };
        let mut stats = json!({"finite":finite, "zeros":zeros, "nan":nan, "inf":inf,
            "coverage":coverage(method,processed,total)});
        if let Some(values) = moments {
            for (key, value) in ["mean", "std", "min", "max", "l2"].into_iter().zip(values) {
                stats[key] = json!(value);
            }
            let mut sample = self.0.sample().to_vec();
            sample.sort_unstable_by(f64::total_cmp);
            for (key, fraction) in [("p1", 0.01), ("p50", 0.5), ("p99", 0.99)] {
                stats[key] = json!(percentile(&sample, fraction));
            }
            let n = sample.len() as u64;
            stats["distribution"] = coverage(
                if n < finite {
                    "finite reservoir"
                } else {
                    "finite values"
                },
                n,
                finite,
            );
            stats["histogram"] = histogram(&sample);
        }
        stats
    }
}

// Accumulate the norm without squaring very small or very large weights directly.
#[derive(Default)]
struct Norm {
    scale: f64,
    squares: f64,
}

impl Norm {
    fn push(&mut self, value: f64) {
        let v = value.abs();
        if v > self.scale {
            self.squares = 1. + self.squares * (self.scale / v).powi(2);
            self.scale = v;
        } else if v > 0. {
            self.squares += (v / self.scale).powi(2);
        }
    }
}

#[derive(Default)]
pub struct Distance {
    reference: Norm,
    delta: Norm,
    pairs: u64,
    seen: u64,
}

impl Distance {
    pub fn pair(&mut self, before: &[f64], after: &[f64]) -> Result<()> {
        if before.len() != after.len() {
            return Err("Tensor lengths differ");
        }
        if before.len() > CHUNK as usize {
            return Err("Oversized tensor chunk");
        }
        self.seen += before.len() as u64;
        for (&a, &b) in before.iter().zip(after) {
            if a.is_finite() && b.is_finite() {
                self.pairs += 1;
                self.reference.push(a);
                self.delta.push(a - b);
            }
        }
        Ok(())
    }

    pub fn result(&self, total: u64) -> Value {
        let mut row = json!({"coverage":coverage("aligned finite pairs",self.pairs,total), "relative_l2":null});
        if self.seen != total || self.pairs != total {
            row["status"] = json!("partial");
            row["reason"] = json!(if self.seen != total {
                "Incomplete tensor reads"
            } else {
                "Nonfinite pairs"
            });
        } else if self.delta.scale == 0. {
            row["status"] = json!("same");
            row["relative_l2"] = json!(0.);
        } else if self.reference.scale == 0. {
            row["status"] = json!("changed");
            row["reason"] = json!("Zero reference norm");
        } else {
            let ratio = (self.delta.scale / self.reference.scale)
                * (self.delta.squares / self.reference.squares).sqrt();
            if ratio.is_finite() {
                row["status"] = json!("changed");
                row["relative_l2"] = json!(ratio);
            } else {
                row["status"] = json!("unknown");
                row["reason"] = json!("Norm overflow");
            }
        }
        row
    }
}

pub fn align(before: &[Value], after: &[Value]) -> Result<Vec<Value>> {
    let mut layers = BTreeMap::new();
    for (i, group) in [before, after].into_iter().enumerate() {
        if group.len() > 16384 {
            return Err("Model exceeds the tensor limit");
        }
        for layer in group {
            let name = layer["name"].as_str().ok_or("Missing tensor name")?;
            if !layer["shape"].is_array() || !layer["dtype"].is_string() {
                return Err("Missing tensor shape or dtype");
            }
            let pair = layers.entry(name).or_insert([None, None]);
            if pair[i].replace(layer).is_some() {
                return Err("Duplicate tensor name");
            }
        }
    }
    let mut rows = Vec::with_capacity(layers.len());
    for (name, [old, new]) in layers {
        let mut row = json!({"name":name, "before":old, "after":new, "relative_l2":null});
        let status = match (old, new) {
            (None, _) => "added",
            (_, None) => "removed",
            (Some(a), Some(b)) => {
                row["dtype_changed"] = json!(a["dtype"] != b["dtype"]);
                row["shape_changed"] = json!(a["shape"] != b["shape"]);
                if a["shape"] != b["shape"] {
                    "reshaped"
                } else if let Some(reason) = a.get("reason").or_else(|| b.get("reason")) {
                    row["reason"] = reason.clone();
                    "unknown"
                } else {
                    "aligned"
                }
            }
        };
        row["status"] = json!(status);
        rows.push(row);
    }
    Ok(rows)
}

pub fn finish(before: &str, after: &str, mut rows: Vec<Value>) -> Value {
    let mut counts = BTreeMap::new();
    for row in &mut rows {
        if row["status"] == "aligned" {
            row["status"] = json!("unknown");
            row["reason"] = json!("Values unavailable");
        } else if row["status"] == "same" && row["dtype_changed"] == true {
            row["status"] = json!("dtype changed");
        }
        *counts
            .entry(row["status"].as_str().unwrap_or("unknown").to_owned())
            .or_insert(0_u32) += 1;
    }
    json!({"kind":"diff","before":before,"after":after,"stats":counts,"layers":rows})
}

pub fn align_json(before: &str, after: &str) -> Result<String> {
    let parse =
        |s: &str| serde_json::from_str::<Vec<Value>>(s).map_err(|_| "Invalid tensor metadata");
    let rows = align(&parse(before)?, &parse(after)?)?;
    serde_json::to_string(&rows).map_err(|_| "Cannot encode alignment")
}

pub fn finish_json(before: &str, after: &str, data: &str) -> Result<String> {
    let rows: Vec<Value> = serde_json::from_str(data).map_err(|_| "Invalid tensor results")?;
    if rows.iter().any(|r| !r.is_object()) {
        return Err("Invalid tensor row");
    }
    Ok(finish(before, after, rows).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_seeded_blocks_and_large_offsets() {
        for (n, seed, starts) in [
            (65536, 42, [2619, 4552, 8294]),
            (4294967400, u64::MAX, [5858791, 335216440, 627627697]),
            (
                (1 << 53) - 1,
                1 << 32,
                [197770844385751, 1089149666252037, 1138746225649434],
            ),
        ] {
            let blocks = ranges(n, false, seed).collect::<Vec<_>>();
            assert_eq!(blocks.len(), 16);
            for (i, &(start, size)) in blocks.iter().enumerate() {
                if i < 3 {
                    assert_eq!(start, starts[i]);
                }
                assert_eq!(size, 1024);
                assert!(start >= n * i as u64 / BLOCKS);
                assert!(start + size as u64 <= n * (i as u64 + 1) / BLOCKS);
            }
        }
        assert_eq!(
            ranges(65537, true, 42).collect::<Vec<_>>(),
            [(0, 65536), (65536, 1)]
        );
        assert_eq!(ranges(u64::MAX, false, 42).count(), 16);
    }

    #[test]
    fn decoding_is_little_endian_and_bounded() {
        let halfs = decode("F16", &[0, 60, 1, 0, 0, 124, 1, 124]).unwrap();
        assert_eq!(&halfs[..3], &[1., 2_f64.powi(-24), f64::INFINITY]);
        assert!(halfs[3].is_nan());
        assert_eq!(decode("bfloat16", &[128, 63, 0, 192]).unwrap(), [1., -2.]);
        assert_eq!(decode("int8", &[0, 255]).unwrap(), [0., -1.]);
        assert_eq!(decode("BOOL", &[0, 3]).unwrap(), [0., 1.]);
        assert!(decode("F32", &[0; 3]).is_err());
        assert!(decode("I8", &vec![0; 65537]).is_err());
        assert!(decode("Q4", &[0]).is_err());
    }

    #[test]
    fn finite_distribution_and_constant_values() {
        let mut stats = Stats::new(42);
        stats.ingest(&[f64::NAN, f64::INFINITY]).unwrap();
        assert!(stats.result(2).get("mean").is_none());
        stats.ingest(&[0., 0.]).unwrap();
        assert_eq!(stats.result(4)["histogram"]["counts"], json!([2]));
        stats.ingest(&[-2., 2.]).unwrap();
        let data = stats.result(10);
        assert_eq!(data["coverage"]["processed"], 6);
        assert_eq!(data["coverage"]["complete"], false);
        assert_eq!(data["mean"], 0.);
        assert_eq!(data["p50"], 0.);
        assert_eq!(data["histogram"]["counts"][16], 2);
    }

    #[test]
    fn distance_matches_across_scales_and_reports_limits() {
        for scale in [1e-300, 1., 1e300] {
            let mut d = Distance::default();
            d.pair(&[scale], &[2. * scale]).unwrap();
            d.pair(&[scale], &[0.]).unwrap();
            assert_eq!(d.result(2)["relative_l2"], 1.);
            assert_eq!(d.result(3)["status"], "partial");
            assert!(d.pair(&[0.], &[]).is_err());
        }
        let mut d = Distance::default();
        assert_eq!(d.result(0)["relative_l2"], 0.);
        d.pair(&[0.], &[1.]).unwrap();
        assert_eq!(d.result(1)["reason"], "Zero reference norm");
        d.pair(&[f64::NAN], &[1.]).unwrap();
        assert_eq!(d.result(2)["reason"], "Nonfinite pairs");
    }

    #[test]
    fn alignment_is_deterministic_and_unread_weights_are_unknown() {
        let layers = [
            json!({"name":"z","shape":[],"dtype":"F32"}),
            json!({"name":"a","shape":[2],"dtype":"F16"}),
        ];
        let mut edited = layers.clone();
        edited[0]["dtype"] = json!("F64");
        edited[1]["shape"] = json!([1, 2]);
        let rows = align(&layers, &edited).unwrap();
        assert_eq!(rows[0]["status"], "reshaped");
        assert_eq!(rows[1]["dtype_changed"], true);
        assert_eq!(
            finish("x", "y", rows)["stats"],
            json!({"reshaped":1,"unknown":1})
        );
        edited[0]["name"] = json!("a");
        assert!(align(&layers, &edited).is_err());
    }
}
