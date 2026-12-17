"""Bounded numeric scans and static inspection."""

import json
import math
from pathlib import Path

import numpy as np

from ._core import Scan
from .report import Report, spark


def tensors(m):
    if hasattr(m, "named_parameters"):
        return dict(m.named_parameters())
    if isinstance(m, dict):
        return m
    if hasattr(m, "coef_"):
        return {key: getattr(m, key) for key in ("coef_", "intercept_") if hasattr(m, key)}
    raise TypeError("Pass a torch module, fitted linear estimator or mapping of named tensors.")


def array(t):
    if hasattr(t, "detach"):
        t = t.detach()
        if t.is_quantized:
            t = t.dequantize()
        if t.is_complex():
            raise TypeError("Select real or imaginary components first")
        if t.is_floating_point() and t.element_size() < 4:
            t = t.float()
        t = t.cpu().numpy()
    a = np.asarray(t)
    if a.dtype.kind not in "fiub":
        raise TypeError("Expected real numeric weights")
    return a


def blocks(t, limit=262144):
    if getattr(t, "is_quantized", False):
        if t.ndim and t.numel() > limit:
            step = max(1, limit // math.prod(t.shape[1:]))
            for part in t.split(step):
                yield from blocks(part.dequantize(), limit)
        else:
            yield from blocks(t.dequantize(), limit)
        return
    if hasattr(t, "numel"):
        if t.numel() > limit and not t.is_contiguous():
            for row in t:
                yield from blocks(row, limit)
            return
        a = t.detach().reshape(-1)
        for i in range(0, a.numel(), limit):
            yield np.ascontiguousarray(array(a[i : i + limit]))
    else:
        a = array(t)
        for i in range(0, a.size, limit):
            yield a.reshape(-1)[i : i + limit] if a.flags.c_contiguous else a.flat[i : i + limit]


def stats(t):
    scan = Scan()
    for block in blocks(t):
        if block.dtype == np.float32:
            scan.add32(block)
        else:
            scan.add64(np.ascontiguousarray(block, dtype=np.float64))
    n, z, nan, inf, m = scan.result()
    return dict(zip(["mean", "std", "min", "max", "l2"], m or [None] * 5)) | {
        "zero_pct": 100 * z / n if n else None,
        "nan": nan,
        "inf": inf,
        "finite": n,
    }


def weights(model, name=None, *, bins=0, axis=None, svd=False, max_matrix_elements=2_000_000):
    entries = tensors(model)
    if bins < 0 or bins > 4096:
        raise ValueError("bins must be between 0 and 4096")
    if name is None and (svd or axis is not None):
        raise ValueError("Select one tensor by name first")
    rows = []
    extra = {}
    for key in [name] if name is not None else entries:
        t = entries[key]
        if axis is not None:
            a = array(t)
            for i, ch in enumerate(np.moveaxis(a, axis, 0)):
                rows.append(dict(channel=i, **stats(ch)))
            continue
        row = dict(
            tensor=key,
            shape=list(np.shape(t)),
            dtype=str(getattr(t, "dtype", "")).removeprefix("torch."),
            **stats(t),
        )
        if getattr(t, "is_quantized", False):
            row["encoding"] = str(t.qscheme()).removeprefix("torch.")
            if "channel" in row["encoding"]:
                extra[key] = {
                    "scales": array(t.q_per_channel_scales()),
                    "zero_points": array(t.q_per_channel_zero_points()),
                    "axis": t.q_per_channel_axis(),
                }
            else:
                row.update(scale=t.q_scale(), zero_point=t.q_zero_point())
        if bins and row["finite"]:
            low, high = row["min"], row["max"]
            h = np.zeros(bins, dtype=np.int64)
            for a in blocks(t):
                part, edges = np.histogram(a[np.isfinite(a)], bins=bins, range=(low, high))
                h += part
            extra.setdefault(key, {}).update(counts=h, edges=edges)
            row["distribution"] = spark(h)
        if svd:
            if len(t.shape) != 2 or math.prod(t.shape) > max_matrix_elements:
                raise ValueError("Choose a small matrix or raise max_matrix_elements")
            singular = np.linalg.svd(array(t).astype(float), compute_uv=False)
            extra.setdefault(key, {})["singular_values"] = singular
            p = singular[singular > 0] / (singular.sum() or 1)
            row["effective_rank"] = float(np.exp(-np.dot(p, np.log(p)))) if len(p) else 0
        rows.append(row)
    return Report(
        "Weights" if axis is None else str(name) + " · channels",
        rows,
        {"engine": "Rust", "statistics": "finite values"},
        extra,
    )


def compare(a, b):
    left, right = tensors(a), tensors(b)
    rows = []
    for k in sorted(left.keys() | right.keys()):
        if k not in left or k not in right:
            rows.append({"tensor": k, "status": "added" if k in right else "removed"})
            continue
        x, y = left[k], right[k]
        if np.shape(x) != np.shape(y):
            rows.append({"tensor": k, "status": "reshaped"})
            continue
        if (getattr(x, "is_quantized", False) or getattr(y, "is_quantized", False)) and (
            str(x.dtype) != str(y.dtype) or x.qscheme() != y.qscheme() or "channel" in str(x.qscheme())
        ):
            rows.append({"tensor": k, "status": "incompatible encoding"})
            continue
        scan = Scan()
        # Align logical offsets even with different strides.
        for start in range(0, math.prod(x.shape), 262144):

            def take(t, start=start):
                if hasattr(t, "detach"):
                    if t.is_contiguous():
                        chunk = array(t.view(-1)[start : start + 262144])
                    else:
                        stop = min(t.numel(), start + 262144)
                        chunk = array(t[np.unravel_index(np.arange(start, stop), t.shape)])
                else:
                    chunk = np.asarray(t).flat[start : start + 262144]
                return np.ascontiguousarray(chunk, dtype=float)

            scan.pair(take(x), take(y))
        n, cosine, l2, largest = scan.difference()
        rows.append(
            {
                "tensor": k,
                "status": "partial" if n < math.prod(x.shape) else ("changed" if l2 else "same"),
                "cosine": cosine,
                "l2_delta": l2,
                "max_delta": largest,
                "pairs": n,
            }
        )
    return Report("Checkpoint comparison", rows, {"alignment": "name and shape", "pairs": "finite only"})


def inspect_file(path):
    """Read model metadata locally. Example: inspect_file('model.safetensors')."""
    path = Path(path)
    if path.suffix == ".onnx":
        import onnx

        from .graph import onnx_nodes

        g = onnx.load(path, load_external_data=False).graph
        return Report(
            "ONNX · declared graph",
            [
                {
                    "operator": n.op_type,
                    "name": n.name,
                    "inputs": ", ".join(n.input),
                    "outputs": ", ".join(n.output),
                }
                for n in g.node
            ],
            {
                "inputs": ", ".join(v.name for v in g.input),
                "outputs": ", ".join(v.name for v in g.output),
                "tensors": len(g.initializer),
            },
            onnx_nodes(g),
        )
    if path.is_dir():
        idx = path / "model.safetensors.index.json"
        if idx.exists():
            return inspect_file(idx)
        paths = sorted(path.glob("*.safetensors"))
    elif path.name.endswith(".safetensors.index.json"):
        files = set(json.loads(path.read_text())["weight_map"].values())
        paths = [(path.parent / p).resolve() for p in sorted(files)]
        if any(not p.is_relative_to(path.parent.resolve()) or p.suffix != ".safetensors" for p in paths):
            raise ValueError("Invalid shard path")
    elif path.suffix == ".safetensors":
        paths = [path]
    else:
        raise ValueError("Use ONNX, SafeTensors or a SafeTensors directory")
    if not paths:
        raise ValueError("No shards found")
    from safetensors import safe_open

    rows = []
    for p in paths:
        with safe_open(str(p), framework="numpy") as f:
            for k in f.keys():  # noqa: SIM118
                tensor = f.get_slice(k)
                shape = tensor.get_shape()
                rows.append(
                    {
                        "tensor": k,
                        "shape": shape,
                        "dtype": tensor.get_dtype(),
                        "elements": math.prod(shape),
                        "file": p.name,
                    }
                )
    return Report(
        "SafeTensors · stored tensors",
        rows,
        {"shards": len(paths), "elements": sum(r["elements"] for r in rows), "graph": "unavailable"},
    )
