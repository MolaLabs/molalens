import json
import subprocess
import sys
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from moladata import Dataset, MolaData


@pytest.fixture
def table():
    return pa.table(
        {
            "price": [1.0, 3.0, 5.0, None, 7.0],
            "label": [1, 0, None, 1, 1],
            "split": ["train", "train", "test", "test", None],
            "note": ["é", "x", "a", None, "abc"],
        }
    )


@pytest.mark.parametrize(
    "kind", ["csv", "tsv", "parquet", "arrow", "stream", "table", "dict", "reader", "pandas"]
)
def test_inputs(tmp_path, table, kind):
    src = tmp_path / f"table.{kind}"
    if kind in ("csv", "tsv"):
        table.to_pandas().to_csv(src, index=False, sep="\t" if kind == "tsv" else ",")
    elif kind == "parquet":
        pq.write_table(table, src, row_group_size=2)
    elif kind in ("stream", "arrow"):
        src = src.with_suffix(".arrow")
        writer = pa.ipc.new_file if kind == "arrow" else pa.ipc.new_stream
        with writer(str(src), table.schema) as out:
            out.write_table(table, max_chunksize=3)
    elif kind == "table":
        src = table
    elif kind == "reader":
        src = table.to_reader(max_chunksize=2)
    elif kind == "dict":
        src = table.to_pydict()
    else:
        src = table.to_pandas()
    p = Dataset(src).profile(target="label", positive=1, split="split", batch_size=2)
    assert p.rows == 5 and p.labels["missing"] == 1 and p.labels["rate"] == 0.75
    assert [(s["name"], s["rate"]) for s in p.splits] == [("train", 0.5), ("test", 1), (None, 1)]
    assert p["note"]["mean"] == 1.5
    assert p["price"]["mean"] == p["price"]["median"] == 4
    assert p["price"]["std"] == pytest.approx(5**0.5)
    assert p["price"]["distribution"]["method"] == "full"
    assert "75.00%" in str(p)
    assert "75.00%" in p._repr_html_()


def test_numeric():
    x = np.arange(10000, dtype=np.float32)
    x[1:4] = np.nan, np.inf, -np.inf
    a = MolaData(x[:, None]).profile(sample_size=200, batch_size=53)["x0"]
    b = Dataset({"x": x}).profile(sample_size=200, batch_size=1024)["x"]
    assert a["distribution"] == b["distribution"]
    assert a["distribution"]["method"] == "sample"
    assert sum(a["distribution"]["counts"]) == 200
    assert a["finite"] == 9997 and a["missing"] == 1 and a["infinite"] == 2
    assert a["zeros"] == 1
    assert a["mean"] == pytest.approx(x[np.isfinite(x)].mean(dtype=float))
    assert abs(a["median"] - 5000) < 1200


def test_projection(tmp_path, table):
    path = tmp_path / "d.parquet"
    pq.write_table(table, path)
    p = Dataset(path).profile(columns=["price"], target="label", positive=0)
    assert list(p.columns) == ["price", "label"]
    assert p.labels["rate"] == 0.25
    with pytest.raises(ValueError):
        Dataset(path).profile(columns=["missing"])


def test_empty():
    p = Dataset(pa.table({"x": pa.array([], type=pa.float32())})).profile(target="x", positive=1)
    assert p.rows == 0 and p.labels["rate"] is None
    assert "—" in p._repr_html_()


def test_invalid_labels():
    p = Dataset({"y": [1.0, float("nan"), None, float("inf"), 0.0]}).profile(target="y", positive=0)
    assert p.labels["invalid"] == 1
    assert p.labels["missing"] == 2
    assert p.labels["labeled"] == 2
    assert p.labels["rate"] == 0.5
    p = Dataset({"y": [None, None]}).profile(target="y", positive=True)
    assert p.labels["missing"] == 2 and p.labels["rate"] is None


def test_categories_and_dates():
    labels = pa.array(["a", "b", "a", None]).dictionary_encode()
    p = Dataset({"label": labels, "time": [date(2020, 1, 1), None, date(2021, 2, 2), None]}).profile(
        target="label"
    )
    assert p["label"]["distinct"] == 2 and p.labels["counts"][0] == {"value": "a", "count": 2}
    assert p["time"]["max"] == "2021-02-02"
    assert "2 classes" in p._repr_html_()


def test_limits():
    data = Dataset({"id": [str(i) for i in range(1100)]})
    assert data.profile(batch_size=64)["id"]["distinct"] is None
    with pytest.raises(ValueError, match="Too many"):
        data.profile(target="id", batch_size=64)
    with pytest.raises(ValueError, match="positive value"):
        Dataset({"y": ["no"]}).profile(target="y", positive=1)


def test_html_and_json(tmp_path):
    p = Dataset({"<x>": ["<script>", "&"]}, name="<img>").profile(target="<x>")
    page = p.export(tmp_path / "profile.html").read_text()
    assert "<img>" not in page and "<script>" not in page and "&lt;script&gt;" in page
    assert json.loads(p.export(tmp_path / "p.json").read_text()) == p.to_dict()


def test_cli(tmp_path):
    f = tmp_path / "input.csv"
    f.write_text("label,x\ntrue,1\nfalse,5\n,9\n")
    path = tmp_path / "profile.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "moladata",
            str(f),
            "--target",
            "label",
            "--positive",
            "true",
            "-o",
            str(path),
        ],
        check=True,
    )
    assert json.loads(path.read_text())["labels"]["rate"] == 0.5


def test_large_integer_bounds():
    x = [10**18 + 1, 10**18 + 2]
    p = Dataset({"id": x}).profile(batch_size=1)
    assert p["id"]["min"] == x[0] and p["id"]["max"] == x[1]
    assert p["id"]["distribution"]["counts"] == [2]
    assert "exact integer bounds" in p._repr_html_()


def test_constant():
    p = Dataset({"x": [1e20] * 10}).profile()
    assert p["x"]["std"] == 0 and p["x"]["distribution"]["counts"] == [10]


def test_multiclass(table):
    p = Dataset(table).profile(target="label", split="split")
    assert p.splits[0]["labeled"] == 2
    assert "train · 2 labeled" in p._repr_html_()


def test_numpy_projection():
    p = Dataset(np.arange(120).reshape(40, 3)).profile(columns=["x1"], batch_size=7)
    assert p["x1"]["min"] == 1 and p["x1"]["max"] == 118
    assert str(p).splitlines()[0].endswith("1 column")
