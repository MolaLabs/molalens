"""Compare a declared or confirmed model interface with dataset evidence."""

from __future__ import annotations

import json
from typing import Any, cast

from moladata import _data

from .schema import Report, validate_report


def _report(value: Any, kind: str) -> Report:
    if not isinstance(value, dict):
        from . import inspect

        value = inspect(value)
    report = validate_report(value)
    if report["kind"] != kind:
        raise ValueError(f"Expected a {kind}")
    return report


def _interface(report: Report) -> dict[str, Any]:
    return {
        "schema_version": report["schema_version"],
        "kind": report["kind"],
        "source": report["source"],
        "modalities": report["modalities"],
        "spec": report["spec"],
        "checks": report["checks"],
        "coverage": {"sample": report["coverage"].get("sample")},
    }


def check(model: Any, dataset: Any) -> dict[str, Any]:
    """Check paths or reports, keeping unsupported comparisons unknown.

    >>> check("detector.onnx", "city-frames/")["status"]
    'unknown'
    """
    left, right = _report(model, "model"), _report(dataset, "dataset")
    interfaces = [_interface(left), _interface(right)]
    data = json.dumps(
        interfaces, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return cast(dict[str, Any], json.loads(_data.compatibility(data.encode())))
