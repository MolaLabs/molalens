"""Full scans of one table larger than the disposable parser's staging allocation."""

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from molalens import index
from molalens.datasets import ScanLimit
from molalens.ranges import inspect_ranges

_MIB = 1024**2


@pytest.mark.parametrize("suffix", ["csv", "tsv", "jsonl", "parquet"])
def test_stream_above_staging_limit(tmp_path, suffix):
    file = tmp_path / ("rows." + suffix)
    value = "Q" * 49152
    if suffix == "parquet":
        table = pa.table(
            {"id": range(1025), "payload": [str(i) + value for i in range(1025)]}
        )
        pq.write_table(
            table, file, compression="NONE", row_group_size=128, use_dictionary=False
        )
    else:
        separator = "\t" if suffix == "tsv" else ","
        with file.open("w") as stream:
            if suffix != "jsonl":
                print("id", "payload", sep=separator, file=stream)
            for i in range(1025):
                if suffix == "jsonl":
                    print(json.dumps({"id": i, "payload": str(i) + value}), file=stream)
                else:
                    print(i, str(i) + value, sep=separator, file=stream)
    size = file.stat().st_size
    assert 48 * _MIB < size < 64 * _MIB
    output = tmp_path / "index"
    with file.open("rb") as source:
        calls = []

        def read(i, start, length):
            assert i == 0 and 0 < length <= 4 * _MIB
            calls.append((start, length))
            source.seek(start)
            return source.read(length)

        def scan(rows, budget=size, requests=13):
            calls.clear()
            return inspect_ranges(
                [file.name],
                [SimpleNamespace(size=size)],
                read,
                budget=budget,
                requests=requests,
                full=True,
                output=output,
                max_rows=rows,
                transfer_only=True,
            )

        report = scan(1025)
        assert len(calls) == 13 and sum(n for _, n in calls) == size
        coverage = report["coverage"]["index"]
        assert (
            coverage["complete"] and coverage["processed"] == coverage["total"] == 1025
        )
        assert index.page(output, column="id", low=1024)["count"] == 1
        used = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
        assert used < 80 * _MIB
        print(file.name, size, "bytes", len(calls), "reads", used, "index bytes")
        current = (output / "current").read_text()
        with pytest.raises(ScanLimit):
            scan(1025, budget=size - 1)
        assert calls == []
        with pytest.raises(ScanLimit):
            scan(1025, requests=12)
        assert calls == []
        with pytest.raises(ScanLimit):
            scan(100)
        assert (output / "current").read_text() == current
