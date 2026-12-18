"""Compare a declared or confirmed model interface with dataset evidence."""

from __future__ import annotations

from typing import Any

from moladata import _data

from .interfaces import compare


def check(model: Any, dataset: Any) -> dict[str, Any]:
    """Check paths or reports, keeping unsupported comparisons unknown.

    >>> check("detector.onnx", "city-frames/")["status"]
    'unknown'
    """
    from . import inspect

    return compare(
        model if isinstance(model, dict) else inspect(model),
        dataset if isinstance(dataset, dict) else inspect(dataset),
        _data.compatibility,
    )
