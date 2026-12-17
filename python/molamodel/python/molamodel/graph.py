"""Capture data dependencies separately from module ownership."""

from .report import Report
from .vision import evaluation


def trace(model, inputs):
    import torch
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp

    with evaluation(model), torch.no_grad():
        try:
            traced = symbolic_trace(model)
        except Exception as exc:
            raise ValueError(
                f"FX could not trace this model. Use architecture() for declared modules. {exc}"
            ) from exc
        if inputs:
            ShapeProp(traced).propagate(*inputs)
    nodes = []
    ids = {}
    for node in traced.graph.nodes:
        label = {"placeholder": "Input", "output": "Output", "get_attr": "Attribute"}.get(node.op)
        op = label or getattr(node.target, "__name__", str(node.target))
        name = node.name
        props = {}
        if node.op == "call_module":
            name = node.target
            layer = traced.get_submodule(name)
            op = type(layer).__name__
            params = list(layer.named_parameters())
            props["parameters"] = sum(p.numel() for _, p in params)
            props["tensors"] = {f"{name}.{k}": list(p.shape) for k, p in params}
            for k in ("kernel_size", "stride", "padding", "in_features", "out_features", "num_heads"):
                value = getattr(layer, k, None)
                if isinstance(value, (tuple, list, str, int)):
                    props[k] = value
        elif node.op == "get_attr":
            name = node.target
        meta = node.meta.get("tensor_meta")
        if hasattr(meta, "shape"):
            props.update(shape=list(meta.shape), dtype=str(meta.dtype).removeprefix("torch."))
        scope = module_path(node)
        if scope:
            props["module"] = scope
        ids[node] = len(nodes)
        nodes.append(dict(name=name, operator=op, parents=[ids[p] for p in node.all_input_nodes], **props))
    return Report(
        "Graph",
        nodes,
        {
            "model": type(model).__name__,
            "source": "PyTorch FX",
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


def module_path(node):
    stack = node.meta.get("nn_module_stack", {})
    return next(reversed(stack.values()))[0] if stack else ""


def exported(model, inputs, kwargs):
    """Trace tensor operations. Keep input and weight values out of the report."""
    import torch

    with evaluation(model), torch.no_grad():
        program = torch.export.export(model, inputs, kwargs, strict=False)
    signature = program.graph_signature
    tensors = {**signature.inputs_to_parameters, **signature.inputs_to_buffers}
    lifted = {}
    rows = []
    ids = {}
    for node in program.graph.nodes:
        if node.op == "placeholder" and node.name not in signature.user_inputs:
            val = node.meta.get("val")
            lifted[node] = (
                tensors.get(node.name, node.name),
                list(val.shape) if hasattr(val, "shape") else [],
            )
            continue
        op = {"placeholder": "Input", "output": "Output"}.get(node.op, str(node.target))
        params = dict(lifted[parent] for parent in node.all_input_nodes if parent in lifted)
        row = {
            "name": node.name,
            "operator": op,
            "parents": [ids[p] for p in node.all_input_nodes if p in ids],
            "module": module_path(node),
        }
        val = node.meta.get("val")
        if hasattr(val, "shape"):
            row.update(
                shape=[int(s) if isinstance(s, int) else str(s) for s in val.shape],
                dtype=str(val.dtype).removeprefix("torch."),
            )
        if params:
            row["tensors"] = params
        ids[node] = len(rows)
        rows.append(row)
    return Report(
        "Graph",
        rows,
        {
            "model": type(model).__name__,
            "source": "torch.export",
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


def onnx_nodes(graph):
    # Keep the original tensor names. ONNX names may themselves contain commas.
    stored = {t.name: list(t.dims) for t in graph.initializer}
    producers = {}
    nodes = []
    for value in graph.input:
        if value.name not in stored:
            producers[value.name] = len(nodes)
            nodes.append({"name": value.name, "operator": "Input", "parents": []})
    for op in graph.node:
        parents = list(dict.fromkeys(producers[v] for v in op.input if v in producers))
        tensors = {v: stored[v] for v in op.input if v in stored}
        for v in op.output:
            if v:
                producers[v] = len(nodes)
        name = op.name or next((v for v in op.output if v), op.op_type)
        nodes.append({"name": name, "operator": op.op_type, "parents": parents, "tensors": tensors})
    for v in graph.output:
        if v.name in producers:
            nodes.append({"name": v.name, "operator": "Output", "parents": [producers[v.name]]})
    return nodes
