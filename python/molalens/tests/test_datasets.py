import csv
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from molalens import adapters, datasets, images, index
from molalens.privacy import portable
from molalens.probe import folder, probe
from PIL import Image

FIXTURES = Path(__file__).parents[3] / "fixtures" / "inputs"


def _inspect(name, **options):
    source = FIXTURES / name
    if not source.exists():
        pytest.skip("Generate inputs with python fixtures/generate.py")
    report = folder(source) if source.is_dir() else probe(source)
    result = datasets.inspect(source, report, **options)
    json.dumps(result, allow_nan=False)
    return result


def test_csv_and_tsv():
    result = _inspect("quoted.csv")
    assert result["structure"]["rows"] == 3
    assert result["spec"]["label"] == "label"
    assert {row["values"]["name"] for row in result["previews"]} == {
        "a,b",
        "two\nlines",
        "</script>",
    }
    score = result["stats"]["columns"][3]
    assert (score["nan"], score["zeros"], score["missing"]) == (1, 1, 1)
    column = _inspect("tiny.tsv")["stats"]["columns"][1]
    assert (column["mean"], column["std"], column["p50"]) == (2, 0.5, 2)


def test_sampling_and_paging(tmp_path):
    result = _inspect("tiny.parquet", limit=10, output=tmp_path)
    assert result["structure"]["rows"] == 100
    assert not result["coverage"]["sample"]["complete"]
    assert {record["locator"]["row_group"] for record in result["previews"]} == set(
        range(5)
    )
    assert _inspect("tiny.parquet", limit=10)["previews"] == result["previews"]
    assert (
        next(c for c in result["checks"] if c["name"] == "duplicate")["status"]
        == "unknown"
    )
    first = index.page(tmp_path, limit=3)
    second = index.page(
        tmp_path, limit=3, cursor=first["next"], selected=first["items"][0]["id"]
    )
    assert second["selected"] == first["items"][0]
    assert (
        index.page(tmp_path, limit=3, cursor=second["previous"])["items"]
        == first["items"]
    )
    with pytest.raises(ValueError, match="cursor"):
        index.page(tmp_path, limit=3, cursor=first["next"], q="different")
    with pytest.raises(InterruptedError):
        _inspect("tiny.parquet", full=True, output=tmp_path, cancel=lambda: True)
    assert index.page(tmp_path)["revision"] == first["revision"]
    _inspect("tiny.parquet", full=True, output=tmp_path)
    assert index.page(tmp_path)["count"] == 100
    assert index.page(tmp_path, revision=first["revision"])["count"] == 10
    with pytest.raises(ValueError, match="cursor"):
        index.page(tmp_path, cursor=first["next"])


def test_histogram_membership(tmp_path):
    result = _inspect("tiny.parquet", output=tmp_path)
    bins = result["stats"]["columns"][2]["histogram"]
    for i, b in enumerate(bins):
        page = index.page(
            tmp_path,
            column="score",
            low=b["low"],
            high=b["high"],
            high_inclusive=i == len(bins) - 1,
        )
        assert page["count"] == b["count"]


def test_chat(tmp_path):
    result = _inspect("chat.jsonl", output=tmp_path, max_characters=4)
    check = {c["name"]: c for c in result["checks"]}
    assert check["empty turn"]["count"] == 2
    assert check["duplicate"]["groups"] == 1
    assert check["long text"]["count"] == 2
    assert result["stats"]["length"]["p99"] == 6
    assert index.page(tmp_path, q="HELLO")["count"] == 2
    assert result["previews"][0]["turns"][0]["role"] == "user"
    for path in ["text.parquet", "text.jsonl"]:
        result = _inspect(path)
        assert "turns" not in result["previews"][0]
        assert result["stats"]["length"]["unit"] == "characters"


@pytest.mark.parametrize("name", ["classes", "images.zip"])
def test_split_leakage(tmp_path, name):
    report = _inspect(name, output=tmp_path)
    leakage = next(c for c in report["checks"] if c["name"] == "split leakage")
    assert (leakage["groups"], leakage["count"]) == (1, 2)
    rows = index.page(tmp_path, issue="split leakage")["items"]
    assert rows[0]["hash"] == rows[1]["hash"]
    assert rows[0]["id"] != rows[1]["id"]
    assert index.page(tmp_path, split="train", label="bus")["count"] == 1
    assert index.page(tmp_path, issue="unreadable image")["count"] == 1
    buffer = io.StringIO()
    index.export_paths(tmp_path, buffer)
    assert len(list(csv.reader(io.StringIO(buffer.getvalue())))) == 3
    data = images.thumbnail(FIXTURES / name, rows[0]["path"], tmp_path / "cache")
    assert Image.open(io.BytesIO(data)).format == "WEBP"
    if name == "classes":
        assert "lens_adapter.py" in report["warnings"][-1]
    else:
        assert rows[0]["locator"]["archive"] == "images.zip"


def test_coco_and_label_join(tmp_path):
    report = _inspect("coco", output=tmp_path)
    rows = {r["path"]: r for r in report["previews"]}
    assert "missing file" in rows["missing.png"]["issues"]
    assert "invalid annotation" in rows["train/taxi/002.png"]["issues"]
    annotations = rows["train/bus/001.png"]["annotations"]
    assert [a["type"] for a in annotations] == ["box", "polygon"]
    assert annotations[0]["extra"]["keypoints"] == [1, 2, 2]
    assert rows["val/bus/001.png"]["annotations"][0]["geometry"]["mask"].startswith(
        "data:image/webp"
    )
    sides = {s["kind"]: s for s in report["sidecars"]}
    manifest = pq.read_table(tmp_path / sides["manifest"]["path"])
    assert len(manifest) == 4
    annotations = pq.read_table(tmp_path / sides["annotations"]["path"])
    assert set(annotations["id"].to_pylist()) <= set(manifest["id"].to_pylist())
    joins = _inspect("labels")["stats"]["joins"][0]
    assert (
        joins["matched"],
        joins["ambiguous"],
        joins["orphan_rows"],
        joins["orphan_files"],
    ) == (1, 1, 1, 2)


def test_masks(tmp_path):
    assert images._runs("12200") == [1, 2, 2, 2, 2]
    assert images._runs("0033N") == [0, 0, 3, 3, 1]
    with pytest.raises(ValueError):
        images._runs("p")
    (tmp_path / "masks").mkdir()
    Image.new("RGB", (24, 32)).save(tmp_path / "a.png")
    Image.new("L", (24, 32), 1).save(tmp_path / "masks/a.png")
    report = datasets.inspect(tmp_path, folder(tmp_path))
    row = report["previews"][0]
    assert row["related"] == ["masks/a.png"]
    assert row["annotations"][0]["geometry"]["value"] == 1


def test_only_explicit_adapter(tmp_path, monkeypatch):
    file = tmp_path / "lens_adapter.py"
    file.write_text(
        'from molalens.adapters import adapter\n@adapter(spec={"label":"answer"})\ndef rows(source):\n    yield {"answer": "a", "path": "some.txt"}\n'
    )
    report = _inspect("tiny.tsv", adapter=file)
    assert report["spec"]["label"] == "answer"
    assert report["previews"][0]["path"] == "some.txt"
    monkeypatch.syspath_prepend(str(tmp_path))
    assert next(iter(adapters.load("lens_adapter:rows")(tmp_path)))["answer"] == "a"
    with pytest.raises(ValueError):
        _inspect("tiny.tsv", adapter=lambda p: [{"path": "../outside"}])


def test_portable_and_scope(tmp_path):
    raw = {
        "api_key": "secret",
        "content": "https://host/file?sig=secret",
        "location": "/Users/private/file.csv",
        "ok": "foo/bar.csv",
    }
    clean = portable(raw)
    assert clean["ok"] == raw["ok"]
    assert "secret" not in str(clean)
    assert "private" not in str(clean)
    assert raw["api_key"] == "secret"
    with pytest.raises(ValueError):
        images.thumbnail(tmp_path, "../outside.png")


def test_parquet_shard_schemas(tmp_path):
    import pyarrow as pa

    pq.write_table(pa.table({"a": [1, 2], "b": [3, 4]}), tmp_path / "a.parquet")
    pq.write_table(pa.table({"a": ["x"], "c": [5]}), tmp_path / "b.parquet")
    report = datasets.inspect(tmp_path, folder(tmp_path), full=True)
    first, second = report["structure"]["shards"]
    assert first["rows"] == 2
    assert "Missing b" in second["schema_difference"]
    assert second["fields"][0]["type"] == "string"
    assert report["stats"]["columns"][0]["type"] == "mixed"
    assert report["stats"]["columns"][1]["missing"] == 1


def test_histograms_cover_all_indexed_values_above_reservoir(tmp_path):
    import pyarrow as pa

    path = tmp_path / "large.parquet"
    pq.write_table(pa.table({"score": range(16500)}), path)
    result = datasets.inspect(path, probe(path), full=True, output=tmp_path / "out")
    column = result["stats"]["columns"][0]
    assert column["quantile_sample"] < column["finite"]
    assert sum(b["count"] for b in column["histogram"]) == 16500
    high = column["histogram"][-1]
    matches = index.page(
        tmp_path / "out",
        column="score",
        low=high["low"],
        high=high["high"],
        high_inclusive=True,
    )
    assert matches["count"] == high["count"]


def test_tag_pages(tmp_path):
    _inspect("classes", output=tmp_path)
    for options in ({"label": "bus"}, {"issue": "split leakage"}):
        for descending in (False, True):
            query = options | {"limit": 1, "descending": descending}
            first = index.page(tmp_path, **query)
            sample = first["items"][0]
            second = index.page(
                tmp_path, cursor=first["next"], selected=sample["id"], **query
            )
            assert second["selected"] == sample
            assert second["items"] != first["items"]
            assert index.page(tmp_path, cursor=second["previous"], **query) == first


def test_column_beyond_summary_and_invalid_selection(tmp_path):
    import molalens as lens

    source = tmp_path / "wide.csv"
    source.write_text(
        ",".join(f"c{i}" for i in range(300))
        + "\n"
        + ",".join(map(str, range(300)))
        + "\n"
    )
    output = tmp_path / "index"
    report = lens.inspect(source, "c299", output=output)
    assert [c["name"] for c in report["stats"]["columns"]] == ["c299"]
    assert report["previews"][0]["values"] == {"c299": 299}
    assert index.page(output, "columns")["count"] == 300
    revision = (output / "current").read_text()
    with pytest.raises(ValueError, match="No column named absent"):
        lens.inspect(source, "absent", output=output)
    assert (output / "current").read_text() == revision


def test_more_classes_than_fit_in_the_report(tmp_path):
    source = tmp_path / "labels.csv"
    source.write_text(
        "label,split\n" + "".join(f"class-{i:03},train\n" for i in reversed(range(260)))
    )
    output = tmp_path / "out"
    result = datasets.inspect(source, probe(source), full=True, output=output)
    assert len(result["stats"]["classes"]) == 256
    assert result["spec"]["classes"][0] == "class-000"
    assert result["spec"]["measured"]["class_count"] == 260
    page = index.page(output, "classes", q="class-259")
    assert page["count"] == 1
    assert page["items"][0]["splits"] == {"train": 1}
    leakage = next(c for c in result["checks"] if c["name"] == "split leakage")
    assert leakage["status"] == "unknown"
    assert leakage["count"] is None


def test_native_column_distribution_keeps_integer_bounds_and_missing_values(tmp_path):
    import pyarrow as pa

    source = tmp_path / "fields.parquet"
    pq.write_table(
        pa.table(
            {
                "number": pa.array([2**60 + 1, 2**60 + 2, None, None], type=pa.int64()),
                "value": [0.0, float("nan"), float("inf"), None],
                "text": ["🙂例", "ü", "", None],
            }
        ),
        source,
    )
    report = datasets.inspect(source, probe(source), full=True)
    number, value, text = report["stats"]["columns"]
    assert number["max"] == 2**60 + 2
    assert number["missing"] == 2
    assert (
        value["finite"]
        == value["zeros"]
        == value["nan"]
        == value["inf"]
        == value["missing"]
        == 1
    )
    assert value["quantile_sample"] == 1
    assert text["p50"] == 1
    assert text["max"] == 2
    assert sum(bin["count"] for bin in text["histogram"]) == 3


def test_role_assignments_refresh_the_index_and_evidence(tmp_path):
    import molalens

    file = tmp_path / "events.csv"
    file.write_text(
        "label,split,id,result,phase,key\n"
        "old,x,A,cat,train,K1\nold,x,A,cat,test,K1\nold,x,B,dog,test,K2\n"
    )
    output = tmp_path / "index"
    before = molalens.inspect(file, output=output)
    assignments = {"label": "result", "split": "phase", "id": "key"}
    report = molalens.inspect(file, roles=assignments, output=output)
    assert report["settings"]["roles"] == assignments
    for role, name in assignments.items():
        assert report["spec"][role] == name
        assert report["spec"]["inferred"][role] == role
    roles = {f["name"]: f["role"] for f in report["spec"]["fields"]}
    assert roles == {
        "label": "feature",
        "split": "feature",
        "id": "feature",
        "result": "label",
        "phase": "split",
        "key": "id",
    }
    assert report["spec"]["classes"] == ["cat", "dog"]
    assert report["stats"]["splits"] == {"train": 1, "test": 2}
    assert [r["id"] for r in report["previews"]] == [
        r["id"] for r in before["previews"]
    ]
    assert len({r["hash"] for r in before["previews"]}) == 3
    assert len({r["hash"] for r in report["previews"]}) == 2
    checks = {c["name"]: c for c in report["checks"]}
    assert checks["split leakage"]["count"] == 2
    assert (
        index.page(output, label="cat", issue="split leakage", split="test")["count"]
        == 1
    )
    assert index.page(output, label="old")["count"] == 0


@pytest.mark.parametrize(
    "requests",
    [
        {"label": "no such field"},
        {"label": "id", "split": "id"},
        {"id": 42},
        {"label": ["x"]},
    ],
)
def test_bad_role_assignments_leave_the_original_profile(tmp_path, requests):
    import molalens

    file = tmp_path / "events.csv"
    file.write_text("label,split,id\ncat,test,A\ndog,train,B\n")
    before = molalens.inspect(file)
    after = molalens.inspect(file, roles=requests)
    assert after["warnings"] and not before["warnings"]
    assert "roles" not in after["settings"]
    for field in ("checks", "spec", "stats", "previews"):
        assert after[field] == before[field]


@pytest.mark.parametrize("streaming", [False, True])
def test_roles_reach_both_range_readers(tmp_path, streaming):
    from molalens.ranges import inspect_ranges

    file = tmp_path / "rows.csv"
    prefix = b"label,result,phase\n"
    body = b"old,cat,train\nold,dog,test\n"
    file.write_bytes(prefix + body * (250000 if streaming else 1))
    with file.open("rb") as stream:
        stream.size = file.stat().st_size

        def read(index, start, length):
            assert index == 0
            stream.seek(start)
            return stream.read(length)

        report = inspect_ranges(
            [file.name],
            [stream],
            read,
            budget=4 * 1024**2,
            limit=2,
            roles={"label": "result", "split": "phase"},
        )
    assert report["spec"]["classes"] == ["cat", "dog"]
    assert report["spec"]["splits"] == ["test", "train"]
    assert report["spec"]["inferred"]["label"] == "label"
    assert report["settings"]["roles"] == {"label": "result", "split": "phase"}
