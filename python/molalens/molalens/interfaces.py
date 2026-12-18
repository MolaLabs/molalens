"""Compare a declared or confirmed model interface with dataset evidence."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast

from .schema import Report, validate_report


def _report(value: Any, kind: str) -> Report:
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


def compare(
    model: Any, dataset: Any, compatibility: Callable[[bytes], bytes]
) -> dict[str, Any]:
    left, right = _report(model, "model"), _report(dataset, "dataset")
    interfaces = [_interface(left), _interface(right)]
    data = json.dumps(
        interfaces, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return cast(dict[str, Any], json.loads(compatibility(data.encode())))
