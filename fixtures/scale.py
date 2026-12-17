"""Measure generated local Parquet against the real native Lens API."""

import json
import resource
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from molalens import datasets, index
from molalens.probe import probe


def size_bytes(data):
    return len(json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode())


def ms(start):
    return (time.perf_counter() - start) * 1000


if len(sys.argv) != 2 or sys.argv[1] not in {"wide", "skew"}:
    raise SystemExit("Usage: python fixtures/scale.py {wide,skew}")
case = sys.argv[1]
with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    if case == "wide":
        data = pa.table(
            {f"value_{i:04d}": pa.array(range(i, i + 128)) for i in range(4096)}
        )
    else:
        n = 100_000
        data = pa.table(
            {
                "id": range(n),
                "label": ["majority"] * (n - 1000) + ["minority"] * 999 + ["unique"],
                "split": ["train"] * 90000 + ["test"] * 10000,
            }
        )
    p = root / "data.parquet"
    pq.write_table(data, p, row_group_size=4096)
    result = {"case": case, "file_bytes": p.stat().st_size, "shape": data.shape}
    start = time.perf_counter()
    meta = probe(p)
    result["probe_ms"] = ms(start)
    start = time.perf_counter()
    report = datasets.inspect(p, meta, output=root, full=True)
    result.update(
        inspect_ms=ms(start),
        report_bytes=size_bytes(report),
        index_bytes=sum(
            f.stat().st_size for f in root.rglob("*") if f.is_file() and f != p
        ),
        coverage=report["coverage"],
        warnings=report["warnings"],
    )
    revision = (root / "current").read_text()
    with sqlite3.connect(
        f"file:{root}/{revision}/index.sqlite?mode=ro", uri=True
    ) as db:
        if case == "wide":
            assert len(report["stats"]["columns"]) == 256
            selected = "value_4095"
            query = 'SELECT body FROM records WHERE collection="columns" AND id=?'
            parameters = [selected]
            calls = [
                ("first", {"collection": "columns"}),
                ("deep", {"collection": "columns", "selected": selected}),
                ("select", {"collection": "columns", "q": selected}),
            ]
        else:
            assert report["coverage"]["sample"]["processed"] == 100_000
            query = "SELECT id,id,body FROM tags CROSS JOIN records USING(id) WHERE collection='examples' AND category='class' AND tags.name=? ORDER BY id LIMIT 51"
            parameters = ["unique"]
            calls = [
                (key, {"label": key}) for key in ("majority", "minority", "unique")
            ]
        result["query_plan"] = db.execute(
            "EXPLAIN QUERY PLAN " + query, parameters
        ).fetchall()
        for key, kwargs in calls:
            start = time.perf_counter()
            page = index.page(root, limit=50, **kwargs)
            result[key] = {
                "ms": ms(start),
                "count": page["count"],
                "items": len(page["items"]),
                "bytes": size_bytes(page),
            }
            if key == "deep":
                assert page["selected"]["name"] == selected
            if key in ["select", "unique"]:
                assert page["count"] == 1
            if key == "majority":
                assert page["count"] == 99000
    result.update(
        client_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024)
    )
    print(json.dumps(result, indent=2))
