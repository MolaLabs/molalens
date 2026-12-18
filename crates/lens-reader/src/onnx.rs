use super::*;
use prost::encoding::{decode_key, decode_varint, WireType};
use prost::Message;

#[derive(Message)]
struct Model {
    #[prost(message, optional, tag = "7")]
    graph: Option<Graph>,
}
#[derive(Message)]
struct Graph {
    #[prost(message, repeated, tag = "1")]
    nodes: Vec<Node>,
    #[prost(message, repeated, tag = "5")]
    weights: Vec<Tensor>,
    #[prost(message, repeated, tag = "11")]
    inputs: Vec<Port>,
    #[prost(message, repeated, tag = "12")]
    outputs: Vec<Port>,
}
#[derive(Message)]
struct Node {
    #[prost(string, repeated, tag = "1")]
    input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    output: Vec<String>,
    #[prost(string, tag = "3")]
    name: String,
    #[prost(string, tag = "4")]
    op: String,
}
#[derive(Message)]
struct Tensor {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    dtype: i32,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(btree_map = "string,string", tag = "13")]
    external: std::collections::BTreeMap<String, String>,
    #[prost(bytes = "bytes", tag = "9")]
    raw: prost::bytes::Bytes,
}
#[derive(Message)]
struct Port {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    t: Option<Type>,
}
#[derive(Message)]
struct Type {
    #[prost(message, optional, tag = "1")]
    tensor: Option<TensorType>,
}
#[derive(Message)]
struct TensorType {
    #[prost(int32, tag = "1")]
    dtype: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<Shape>,
}
#[derive(Message)]
struct Shape {
    #[prost(message, repeated, tag = "1")]
    dims: Vec<Dim>,
}
#[derive(Message)]
struct Dim {
    #[prost(int64, optional, tag = "1")]
    size: Option<i64>,
}

fn dtype(t: i32) -> &'static str {
    [
        "unknown",
        "float32",
        "uint8",
        "int8",
        "uint16",
        "int16",
        "int32",
        "int64",
        "string",
        "bool",
        "float16",
        "float64",
        "uint32",
        "uint64",
        "complex64",
        "complex128",
        "bfloat16",
    ]
    .get(t as usize)
    .copied()
    .unwrap_or("unknown")
}

fn ports(items: Vec<Port>) -> Vec<Value> {
    items
        .into_iter()
        .map(|p| {
            let t = p.t.and_then(|x| x.tensor).unwrap_or_default();
            let shape = t.shape.map(|s| {
                s.dims
                    .iter()
                    .map(|d| d.size.unwrap_or(-1))
                    .collect::<Vec<_>>()
            });
            json!({"name":p.name,"dtype":dtype(t.dtype),"shape":shape})
        })
        .collect()
}

const INVALID: &str = "Invalid or incomplete ONNX graph";
type Span = Option<(u64, u64)>;

fn check_size(g: &Graph) -> Result<()> {
    if g.nodes.len() > 4096 || g.weights.len() > 4096 || g.inputs.len() + g.outputs.len() > 1024 {
        return Err("ONNX graph exceeds probe limit");
    }
    Ok(())
}

pub fn graph(source: &mut Source) -> Result<Value> {
    if source.size > 2 * 1024 * 1024 {
        return Ranges {
            source,
            start: 0,
            bytes: Vec::new(),
        }
        .model();
    }
    let data = prost::bytes::Bytes::from(source.range(0, source.size)?);
    let g = Model::decode(data.clone())
        .ok()
        .and_then(|m| m.graph)
        .ok_or(INVALID)?;
    check_size(&g)?;
    let spans = g
        .weights
        .iter()
        .map(|w| {
            (w.raw.as_ptr() as usize)
                .checked_sub(data.as_ptr() as usize)
                .filter(|i| !w.raw.is_empty() && *i <= data.len() - w.raw.len())
                .map(|i| (i as u64, w.raw.len() as u64))
        })
        .collect();
    summary(g, spans)
}

// Keep nearby headers in one read. Skip tensor bodies by their absolute end.
struct Ranges<'a, 'b> {
    source: &'a mut Source<'b>,
    start: u64,
    bytes: Vec<u8>,
}

impl Ranges<'_, '_> {
    fn read(&mut self, start: u64, length: u64) -> Result<&[u8]> {
        if start < self.start || start + length > self.start + self.bytes.len() as u64 {
            self.start = start;
            self.bytes = self
                .source
                .range(start, length.max(32 * 1024).min(self.source.size - start))?;
        }
        slice(&self.bytes, (start - self.start) as usize, length as usize)
    }

    // Validate the field against its enclosing message before following a length.
    fn field(&mut self, at: &mut u64, end: u64) -> Result<(u32, Option<u64>)> {
        let n = (end - *at).min(20);
        let mut header = self.read(*at, n)?;
        let (tag, wire) = decode_key(&mut header).map_err(|_| INVALID)?;
        let length = match wire {
            WireType::LengthDelimited => decode_varint(&mut header).map_err(|_| INVALID)?,
            WireType::Varint => {
                decode_varint(&mut header).map_err(|_| INVALID)?;
                0
            }
            WireType::SixtyFourBit => 8,
            WireType::ThirtyTwoBit => 4,
            _ => return Err(INVALID),
        };
        let payload = *at + (n - header.len() as u64);
        if length > end - payload {
            return Err(INVALID);
        }
        *at = payload + length;
        Ok((tag, (wire == WireType::LengthDelimited).then_some(payload)))
    }

    fn tensor(&mut self, mut at: u64, end: u64) -> Result<(Tensor, Span)> {
        let mut tensor = Tensor::default();
        let mut raw = None;
        while at < end {
            let start = at;
            let (tag, payload) = self.field(&mut at, end)?;
            match tag {
                9 => {
                    let offset = payload.ok_or(INVALID)?;
                    raw = (offset != at).then_some((offset, at - offset));
                }
                1 | 2 | 8 | 13 => tensor
                    .merge(self.read(start, at - start)?)
                    .map_err(|_| INVALID)?,
                _ => {}
            }
        }
        Ok((tensor, raw))
    }

    fn model(&mut self) -> Result<Value> {
        let size = self.source.size;
        let mut at = 0;
        let mut graph = None;
        let mut spans = Vec::new();
        while at < size {
            let (tag, payload) = self.field(&mut at, size)?;
            if tag != 7 {
                continue;
            }
            let g = graph.get_or_insert_with(Graph::default);
            let mut cursor = payload.ok_or(INVALID)?;
            while cursor < at {
                let start = cursor;
                let (tag, payload) = self.field(&mut cursor, at)?;
                match tag {
                    5 => {
                        let (tensor, span) = self.tensor(payload.ok_or(INVALID)?, cursor)?;
                        g.weights.push(tensor);
                        spans.push(span);
                    }
                    1 | 11 | 12 => g
                        .merge(self.read(start, cursor - start)?)
                        .map_err(|_| INVALID)?,
                    _ => {}
                }
                check_size(g)?;
            }
        }
        summary(graph.ok_or(INVALID)?, spans)
    }
}

fn summary(g: Graph, spans: Vec<Span>) -> Result<Value> {
    let mut nodes = vec![];
    let mut edges = vec![];
    let mut outputs = std::collections::BTreeMap::new();
    for (id, n) in g.nodes.iter().enumerate() {
        nodes.push(json!({"id":id,"op":n.op,"name":n.name}));
        for output in &n.output {
            if !output.is_empty() && outputs.insert(output, id).is_some() {
                return Err("Duplicate ONNX output");
            }
        }
    }
    for (to, n) in g.nodes.iter().enumerate() {
        for input in &n.input {
            if let Some(from) = outputs.get(input) {
                edges.push(json!({"from":from,"to":to,"name":input}));
            }
            if edges.len() > 16384 {
                return Err("Too many ONNX edges");
            }
        }
    }
    let mut layers = vec![];
    for (w, span) in g.weights.into_iter().zip(spans) {
        if let Some(file) = w.external.get("location") {
            if !safe_path(file) {
                return Err("External tensor leaves selected source");
            }
        }
        let (offset, length) = span.unzip();
        layers.push(
            json!({"name":w.name,"shape":w.dims,"dtype":dtype(w.dtype),"external":w.external,"offset":offset,"length":length}),
        );
    }
    Ok(
        json!({"nodes":nodes,"edges":edges,"layers":layers,"inputs":ports(g.inputs),"outputs":ports(g.outputs)}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::bytes::Bytes;

    const MIB: usize = 1024 * 1024;

    fn fixture(size: usize) -> Vec<u8> {
        let model = Model {
            graph: Some(Graph {
                nodes: vec![Node {
                    input: vec!["x".into()],
                    output: vec!["y".into()],
                    op: "Relu".into(),
                    name: "relu".into(),
                }],
                weights: vec![Tensor {
                    name: "x".into(),
                    dims: vec![(size / 4) as i64],
                    dtype: 1,
                    raw: Bytes::from(vec![0; size]),
                    ..Default::default()
                }],
                outputs: vec![Port {
                    name: "y".into(),
                    t: None,
                }],
                ..Default::default()
            }),
        };
        let mut bytes = vec![8, 10];
        model.encode(&mut bytes).unwrap();
        bytes
    }

    fn inspect(data: &[u8]) -> Value {
        let mut transferred = 0;
        let report = probe("model.onnx", data.len() as u64, &mut |offset, n| {
            transferred += n;
            Some(data[offset as usize..offset as usize + n].to_vec())
        });
        assert!(transferred < MIB);
        report
    }

    #[test]
    fn large_raw_tensor_keeps_absolute_offset_and_later_outputs() {
        let size = 12 * MIB;
        let bytes = fixture(size);
        let report = inspect(&bytes);
        let g = &report["structure"];
        assert_eq!(g["nodes"][0], json!({"op":"Relu","name":"relu","id":0}));
        assert_eq!(g["outputs"][0]["name"], "y");
        let layer = &g["layers"][0];
        assert_eq!(layer["shape"], json!([3 * MIB]));
        assert_eq!(layer["length"], size);
        let offset = layer["offset"].as_u64().unwrap() as usize;
        assert_ne!(bytes[offset - 1], 0);
        assert!(bytes[offset..offset + size].iter().all(|b| *b == 0));
        assert_ne!(bytes[offset + size], 0);
    }

    #[test]
    fn rejects_truncated_graph_and_raw_fields_outside_the_tensor() {
        let mut bytes = fixture(3 * MIB);
        assert_eq!(inspect(&bytes[..bytes.len() - 1])["error"], INVALID);
        let tag = bytes.iter().position(|&b| b == 9 << 3 | 2).unwrap();
        bytes[tag + 1] += 1;
        assert_eq!(inspect(&bytes)["error"], INVALID);
        bytes[tag + 1..tag + 11].fill(255);
        assert_eq!(inspect(&bytes)["error"], INVALID);
        bytes[tag] = 9 << 3;
        bytes[tag + 1] = 1;
        assert_eq!(inspect(&bytes)["error"], INVALID);
    }
}
