// torch.export archives store the graph separately from tensor storage.
use super::*;
use std::collections::BTreeMap;

fn dtype(value: &Value) -> &'static str {
    match value.as_u64() {
        Some(1) => "U8",
        Some(2) => "I8",
        Some(3) => "I16",
        Some(4) => "I32",
        Some(5) => "I64",
        Some(6) => "F16",
        Some(7) => "F32",
        Some(8) => "F64",
        Some(12) => "BOOL",
        Some(13) => "BF16",
        Some(28) => "U16",
        Some(34) => "U32",
        Some(35) => "U64",
        _ => "unknown",
    }
}

fn dims(values: &Value) -> Option<Vec<u64>> {
    let list = values.as_array()?;
    if list.len() > 32 {
        return None;
    }
    list.iter().map(|d| d["as_int"].as_u64()).collect()
}

fn layers(weights: &Value) -> Result<Vec<Value>> {
    let mut layers = vec![];
    if let Some(items) = weights["config"].as_object() {
        for (name, item) in items {
            let meta = &item["tensor_meta"];
            let Some(shape) = dims(&meta["sizes"]) else {
                continue;
            };
            let mut row = json!({"name":name,"shape":shape,"dtype":dtype(&meta["dtype"])});
            if let (Some(key), Some(stride), Some(offset)) = (
                item["path_name"].as_str(),
                dims(&meta["strides"]),
                meta["storage_offset"]["as_int"].as_u64(),
            ) {
                if item["use_pickle"] == false
                    && meta["layout"] == 7
                    && safe_path(key)
                    && !key.contains('/')
                {
                    let elements = shape
                        .iter()
                        .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                        .ok_or("Tensor too large")?;
                    row["storage"] = json!(format!("weights/{key}"));
                    row["storage_elements"] = json!(elements);
                    row["storage_offset"] = json!(offset);
                    row["stride"] = json!(stride);
                }
            }
            layers.push(row);
        }
    }
    Ok(layers)
}

fn name(item: &Value) -> Option<&str> {
    item["as_tensor"]["name"].as_str()
}

pub fn inspect(program: &Value, weights: &Value) -> Result<Value> {
    let graph = &program["graph_module"]["graph"];
    let mut nodes = vec![];
    let mut edges = vec![];
    let mut produced = BTreeMap::new();
    let ops = graph["nodes"]
        .as_array()
        .ok_or("Missing torch.export graph")?;
    if ops.len() > 4096 {
        return Err("Too many Torch operators");
    }
    for (id, op) in ops.iter().enumerate() {
        let target = op["target"].as_str().ok_or("Missing Torch operator")?;
        nodes.push(json!({"id":id,"op":target,"name":op["name"].as_str().unwrap_or("")}));
        for input in op["inputs"].as_array().into_iter().flatten() {
            if let Some(key) = name(&input["arg"]) {
                if let Some(from) = produced.get(key) {
                    edges.push(json!({"from":from,"to":id,"name":key}));
                }
            }
        }
        for output in op["outputs"].as_array().into_iter().flatten() {
            if let Some(key) = name(output) {
                if produced.insert(key, id).is_some() {
                    return Err("Duplicate Torch graph output");
                }
            }
        }
    }
    let inputs = program["graph_module"]["signature"]["input_specs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| name(&v["user_input"]["arg"]));
    let outputs = graph["outputs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(name);
    let port = |key: &str| {
        let meta = &graph["tensor_values"][key];
        json!({"name":key,"shape":dims(&meta["sizes"]),"dtype":dtype(&meta["dtype"])})
    };
    Ok(
        json!({"exported":true,"nodes":nodes,"edges":edges,"inputs":inputs.map(port).collect::<Vec<_>>(),"outputs":outputs.map(port).collect::<Vec<_>>(),"layers":layers(weights)?}),
    )
}
