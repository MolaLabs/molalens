"""Project a portable dataset report into MolaBoard registry fields."""

import json
from typing import Any

_MAX_DRIFT_BYTES = 1024**2


def dataset_details(report: dict[str, Any]) -> dict[str, Any]:
    """Return measured details from the dataset report.

    >>> dataset_details(report)["format"]
    'csv'
    """
    structure = report["structure"]
    sample = report["coverage"]["sample"]
    fields = report["spec"].get("fields", [])
    details = {
        "format": structure["format"],
        "columns": [
            {"name": v["name"], "type": v["type"]}
            for v in fields
            if len(v["name"]) <= 1000 and len(v["type"]) <= 64
        ],
        "splits": [
            {"name": name, **({"rows": n} if sample["complete"] else {})}
            for name, n in report["stats"].get("splits", {}).items()
            if 0 < len(name) <= 64
        ],
    }
    if sample["total"] is not None:
        details["rows"] = sample["total"]
    return details


def drift_preview(report: dict[str, Any]) -> dict[str, Any] | None:
    """Project measured Lens columns into the drift service's existing contract.

    >>> drift_preview(report)["profile"]["rows"]
    100
    """
    sample = report["coverage"]["sample"]
    measured = sample["processed"]
    columns = []
    for field in report["stats"].get("columns", [])[:200]:
        if (
            not measured
            or "missing" not in field
            or len(field["name"]) > 1000
            or len(field["type"]) > 64
        ):
            continue
        column = {
            "name": field["name"],
            "type": field["type"],
            "kind": {
                "numeric": "number",
                "boolean": "bool",
                "categorical": "category",
                "text": "text",
            }.get(field["kind"], "other"),
            "measured": measured,
            "empty_share": field["missing"] / measured,
            "histogram": [
                {"start": v["low"], "end": v["high"], "count": v["count"]}
                for v in field.get("histogram", [])[:50]
            ],
        }
        for key in ("mean", "min", "max", "distinct"):
            if key in field:
                column[key] = field[key]
        present = measured - field["missing"]
        top = field.get("top", [])
        if present and top and sum(v["count"] for v in top) == present:
            if field["kind"] == "boolean":
                column["mean"] = (
                    sum(v["count"] for v in top if v["value"] is True) / present
                )
            elif field["kind"] in ("text", "categorical") and all(
                isinstance(v["value"], str)
                and len(v["value"]) <= 1000
                and v["value"] != "[redacted]"
                for v in top
            ):
                column["kind"] = "category"
                column["frequent"] = [
                    {"value": v["value"], "share": v["count"] / present} for v in top
                ]
        columns.append(column)
    if not columns:
        return None
    names = [v["name"] for v in columns]
    rows = []
    for item in report["previews"][:100]:
        values = item.get("values", {})
        row = []
        for name in names:
            v = values.get(name)
            row.append(
                v if isinstance(v, (bool, float, int)) or v is None else str(v)[:1000]
            )
        rows.append(row)
    result = {
        "profile": {"columns": columns, "rows": sample["total"]},
        "sample": {"columns": names, "rows": rows},
    }
    while rows and len(json.dumps(result).encode()) > _MAX_DRIFT_BYTES:
        del rows[len(rows) // 2 :]
    if len(json.dumps(result).encode()) > _MAX_DRIFT_BYTES:
        for column in columns:
            column["histogram"] = []
    return result if len(json.dumps(result).encode()) <= _MAX_DRIFT_BYTES else None
