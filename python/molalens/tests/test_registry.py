import json

from molalens.registry import drift_preview


def test_drift_uses_measured_rows_and_only_columns_with_statistics():
    field = {
        "name": "seats",
        "type": "int64",
        "kind": "numeric",
        "missing": 1,
        "distinct": 2,
        "min": 3,
        "max": 8,
        "mean": 5.5,
        "histogram": [{"low": 3, "high": 8, "count": 2}],
    }
    report = {
        "coverage": {"sample": {"processed": 3, "total": 1000}},
        "stats": {
            "columns": [field, {"name": "other", "kind": "mixed", "type": "mixed"}]
        },
        "previews": [{"values": {"seats": v}} for v in (3, None, 8)],
    }
    projection = drift_preview(report)

    assert projection["profile"]["rows"] == 1000
    [column] = projection["profile"]["columns"]
    assert column["measured"] == 3 and column["empty_share"] == 1 / 3
    assert (column["mean"], column["min"], column["max"], column["distinct"]) == (
        5.5,
        3,
        8,
        2,
    )
    assert column["histogram"] == [{"start": 3, "end": 8, "count": 2}]
    assert projection["sample"] == {"columns": ["seats"], "rows": [[3], [None], [8]]}


def test_drift_bounds_wide_tables_text_and_rows_without_changing_lens_values():
    columns = [
        {"name": str(i), "type": "string", "kind": "text", "missing": 0}
        for i in range(220)
    ]
    values = {str(i): "x" * 1400 for i in range(220)}
    report = {
        "coverage": {"sample": {"processed": 110, "total": 110}},
        "stats": {"columns": columns},
        "previews": [{"values": values}] * 110,
    }
    projection = drift_preview(report)

    assert len(json.dumps(projection).encode()) <= 1024**2
    assert len(projection["profile"]["columns"]) == 200
    rows = projection["sample"]["rows"]
    assert 0 < len(rows) < 100 and rows[0][0] == "x" * 1000
    assert len(report["previews"]) == 110 and values["0"] == "x" * 1400
