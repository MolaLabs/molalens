use super::*;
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

pub fn graph(bytes: &[u8]) -> Result<Value> {
    let data = prost::bytes::Bytes::copy_from_slice(bytes);
    let g = Model::decode(data.clone())
        .ok()
        .and_then(|m| m.graph)
        .ok_or("Invalid or incomplete ONNX graph")?;
    if g.nodes.len() > 4096 || g.weights.len() > 4096 || g.inputs.len() + g.outputs.len() > 1024 {
        return Err("ONNX graph exceeds probe limit");
    }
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
    for w in g.weights {
        if let Some(file) = w.external.get("location") {
            if !safe_path(file) {
                return Err("External tensor leaves selected source");
            }
        }
        let offset = (w.raw.as_ptr() as usize)
            .checked_sub(data.as_ptr() as usize)
            .filter(|i| !w.raw.is_empty() && *i <= data.len() - w.raw.len());
        layers.push(
            json!({"name":w.name,"shape":w.dims,"dtype":dtype(w.dtype),"external":w.external,"offset":offset,"length":offset.map(|_|w.raw.len())}),
        );
    }
    Ok(
        json!({"nodes":nodes,"edges":edges,"layers":layers,"inputs":ports(g.inputs),"outputs":ports(g.outputs)}),
    )
}
