"""Read saved Lens reports without importing native parsers."""

from typing import Any

from .interfaces import compare
from .runtime import compatibility


def check(model: Any, dataset: Any) -> dict[str, Any]:
    """Compare two saved reports. Paths and file objects are not accepted.

    >>> check(model_report, dataset_report)["kind"]
    'check'
    """
    return compare(model, dataset, compatibility)
