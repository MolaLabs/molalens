"""Compare a declared or confirmed model interface with dataset evidence."""

from __future__ import annotations

import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from .schema import Report, validate_report


def _report(value: Any, kind: str) -> Report:
    if not isinstance(value, dict):
        from . import inspect

        value = inspect(value)
    report = validate_report(value)
    if report["kind"] != kind:
        raise ValueError(f"Expected a {kind}")
    return report


def _effective(report: Report) -> dict[str, Any]:
    spec = report["spec"]
    confirmed = spec.get("confirmed", {})
    data = spec.get("inferred", {}) | spec | spec.get("measured", {}) | spec.get("declared", {}) | confirmed
    if "label" in confirmed and confirmed["label"] != spec.get("label") and "classes" not in confirmed:
        data.pop("classes", None)
        data.pop("class_count", None)
    return data


def _result(name: str, status: str, message: str) -> dict[str, Any]:
    return {"name": name, "status": status, "message": message}


def _equal(name: str, expected: Any, actual: Any) -> dict[str, Any]:
    if expected is None or actual is None:
        return _result(name, "unknown", "Missing model or dataset metadata")
    if expected == actual:
        return _result(name, "pass", f"Both specify {expected}")
    return _result(name, "fail", f"Expected {expected}, found {actual}")


def _modality(model: dict[str, Any], data: dict[str, Any], complete: bool) -> Iterator[dict[str, Any]]:
    choices: list[str] = data.get("modalities") or []
    expected = model.get("input_modality")
    if not expected or not choices:
        yield _result("Input modality", "unknown", "Confirm the input modality")
    elif expected in choices:
        yield _result("Input modality", "pass", expected)
    else:
        yield _result("Input modality", "fail", f"Expected {expected}, found {', '.join(choices)}")


def _table(model: dict[str, Any], data: dict[str, Any], complete: bool) -> Iterator[dict[str, Any]]:
    required: list[Any] = model.get("columns") or []
    if not required and model.get("input_modality") != "tabular":
        return
    names = [x if isinstance(x, str) else x["name"] for x in required]
    fields: list[dict[str, Any]] = data.get("fields") or []
    roles = {"target": "label", "id": "id", "split": "split", "label": "label"}
    selected = data.get("confirmed", {})
    excluded = [data.get(role) for role in roles.values()]
    available = [
        x["name"] for x in fields
        if x["name"] not in excluded
        and (x.get("role") not in roles or roles[x["role"]] in selected)
    ]
    for role in ("label", "split", "id"):
        if fields and selected.get(role) and all(f["name"] != selected[role] for f in fields):
            yield _result(role.title() + " column", "fail", f"Missing {selected[role]}")
    if not fields:
        yield _result("Columns", "unknown", "No measured column names")
        return
    if names:
        missing = [n for n in names if n not in available]
        if missing:
            yield _result("Columns", "fail", "Missing " + ", ".join(missing[:8]))
        elif names != available:
            yield _result("Columns", "warning", "Select features in model order")
        else:
            yield _result("Columns", "pass", f"All {len(names)} columns match in order")
    else:
        yield _result("Columns", "unknown", "The model does not name its columns")
    inputs: list[dict[str, Any]] = model.get("inputs") or []
    if len(inputs) == 1:
        shape: list[int] = inputs[0].get("shape") or []
        if len(shape) == 2 and shape[1] > 0:
            yield _equal("Input width", shape[1], len(available))


def _image(model: dict[str, Any], data: dict[str, Any], complete: bool) -> Iterator[dict[str, Any]]:
    if model.get("input_modality") != "image":
        return
    dims: list[dict[str, Any]] = data.get("dimensions") or []
    size = model.get("image_size")
    channels = model.get("num_channels")
    h = w = None
    if type(size) is int:
        h = w = size
    elif isinstance(size, list) and len(cast(list[Any], size)) == 2:
        h, w = cast(list[Any], size)
    inputs: list[dict[str, Any]] = model.get("inputs") or []
    shape = inputs[0].get("shape") if len(inputs) == 1 else None
    if shape and len(shape) == 4:
        first, last = shape[1] in (1, 3, 4), shape[3] in (1, 3, 4)
        layout = model.get("layout")
        if layout == "NCHW" or (not layout and first and not last):
            channels, h, w = shape[1:]
        elif layout == "NHWC" or (not layout and last and not first):
            h, w, channels = shape[1:]
    expected = {k: v for k, v in (("width", w), ("height", h), ("channels", channels)) if type(v) is int and v > 0}
    name = "Input dimensions"
    if not dims or not expected:
        yield _result(name, "unknown", "Provide image dimensions and a fixed input layout")
        return
    for dim in dims:
        for key, value in expected.items():
            if dim.get(key) is not None and value != dim[key]:
                yield _result(name, "fail", f"Expected {key} {value}, found {dim[key]}. No resize assumed.")
                return
    if any(dim.get(key) is None for dim in dims for key in expected):
        yield _result(name, "unknown", "Some dimensions are unavailable")
    elif complete:
        yield _result(name, "pass", "All measured dimensions match")
    else:
        yield _result(name, "warning", "Only the sampled dimensions match")


def _classes(model: dict[str, Any], data: dict[str, Any], complete: bool) -> Iterator[dict[str, Any]]:
    expected: list[str] = model.get("classes") or []
    actual: list[str] = data.get("classes") or []
    if not (expected or actual or model.get("num_labels") or model.get("task") == "classification"):
        return
    count = model.get("num_labels") or (len(expected) if expected else None)
    outputs: list[dict[str, Any]] = model.get("outputs") or []
    if len(outputs) == 1 and model.get("task") == "classification":
        shape: list[int] = outputs[0].get("shape") or []
        if len(shape) == 2 and shape[1] > 1:
            if count and count != shape[1]:
                yield _equal("Declared output width", count, shape[1])
            count = shape[1]
    declared = data.get("declared", {}).get("classes")
    confirmed = data.get("confirmed", {}).get("classes")
    ordered = bool(declared or confirmed)
    if count and actual and (complete or ordered or len(actual) > count):
        yield _equal("Output classes", count, len(actual))
    else:
        yield _result("Output classes", "unknown", "Output size or complete class count unavailable")
    if not expected or not actual:
        yield _result("Class mapping", "unknown", "Declare both label orders")
    elif not set(actual).issubset(expected):
        yield _result("Class mapping", "fail", "Some dataset classes have no model label")
    elif not ordered:
        yield _result("Class mapping", "unknown", "Dataset class order is unconfirmed")
    elif actual != expected:
        yield _result("Class mapping", "fail", "Label order or membership differs")
    else:
        yield _result("Class mapping", "pass", "Names and order match")


def _vocabulary(model: dict[str, Any], data: dict[str, Any], complete: bool) -> Iterator[dict[str, Any]]:
    if model.get("input_modality") != "text" and not model.get("vocab_size"):
        return
    size = model.get("vocab_size")
    highest = model.get("max_token_id")
    name = "Tokenizer vocabulary"
    if type(size) is not int or type(highest) is not int:
        yield _result(name, "unknown", "Tokenizer IDs or embedding capacity unavailable")
    elif highest >= size:
        yield _result(name, "fail", f"Token ID {highest} exceeds the last embedding row {size - 1}")
    else:
        yield _result(name, "pass", f"Tokenizer IDs fit {size} embeddings")
    if type(data.get("max_token_id")) is int and type(size) is int:
        if data["max_token_id"] >= size:
            yield _result("Dataset token IDs", "fail", "Some token IDs exceed embedding capacity")
        else:
            yield _result("Dataset token IDs", "pass" if complete else "warning", "Observed IDs fit the embedding table")
    else:
        yield _result("Text coverage", "unknown", "No dataset token IDs measured with this tokenizer")


CHECKS = [_modality, _table, _image, _classes, _vocabulary]


def check(model: Any, dataset: Any) -> dict[str, Any]:
    """Check paths or reports, keeping unsupported comparisons unknown.

    >>> check("detector.onnx", "city-frames/")["status"]
    'unknown'
    """
    left, right = _report(model, "model"), _report(dataset, "dataset")
    if any(r["source"].get("evidence") == "publisher" for r in (left, right)):
        results = [_result("Publisher adapter", "unknown", "Compatibility needs independently verified measurements.")]
    else:
        interface = _effective(left)
        data = _effective(right)
        data.setdefault("modalities", right["modalities"])
        complete = right["coverage"].get("sample", {}).get("complete", False)
        results = [row for compare in CHECKS for row in compare(interface, data, complete)]
        results.extend(row for report in (left, right) for row in report["checks"])
    states = {item.get("status", "unknown") for item in results}
    status = next((v for v in ("fail", "warning", "unknown") if v in states), "pass" if states == {"pass"} else "unknown")
    names = [Path(str(r["source"].get("name") or r["kind"])).name for r in (left, right)]
    return {
        "kind": "check",
        "model": names[0],
        "dataset": names[1],
        "checks": results,
        "status": status,
        "command": shlex.join(["lens", "check", "--json", "--", *names]),
    }
