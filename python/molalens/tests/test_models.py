import json
import pickle
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
from molalens.checks import check
from molalens.index import page
from molalens.models import diff, inspect
from molalens.probe import probe
from molalens.schema import validate_report

FIXTURES = Path(__file__).parents[3] / "fixtures" / "inputs"


def _file(name):
    file = FIXTURES / name
    if not file.exists():
        pytest.skip(f"Run python fixtures/generate.py to build {name}")
    return file


def _save(file, **values):
    header = {}
    raw = bytearray()
    for name, value in values.items():
        dtype = {"float32": "F32", "float64": "F64"}[value.dtype.name]
        header[name] = {
            "shape": value.shape,
            "dtype": dtype,
            "data_offsets": [len(raw), len(raw) + value.nbytes],
        }
        raw.extend(value.tobytes())
    encoded = json.dumps(header).encode()
    file.write_bytes(len(encoded).to_bytes(8, "little") + encoded + raw)
    return file


def _inspect(file, **options):
    if file.is_dir():
        first = next(p for p in file.iterdir() if p.suffix in (".safetensors", ".onnx"))
        report = probe(first)
        report["source"]["name"] = file.name
    else:
        report = probe(file)
    result = validate_report(inspect(file, report, **options))
    assert str(file.parent.absolute()) not in json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize(
    ("name", "mean"),
    [
        ("torch.pt", 5.5),
        ("legacy.bin", 5.5),
        ("tiny.gguf", 1.5),
        ("tiny.onnx", 5.5),
        ("external", 5.5),
        ("hf", 5.5),
    ],
)
def test_formats(name, mean):
    report = _inspect(_file(name))
    for layer in report["structure"]["layers"]:
        assert layer["stats"]["mean"] == mean
        assert layer["stats"]["p50"] == mean
        assert sum(layer["stats"]["histogram"]["counts"]) == layer["params"]
    assert report["coverage"]["values"]["complete"]
    if name == "hf":
        assert report["stats"]["params"] == 24
        assert report["spec"]["inferred"]["input_modality"] == "text"
        assert report["spec"]["measured"]["max_token_id"] == 1
    if name == "tiny.onnx":
        assert report["structure"]["edges"] == [{"from": 0, "to": 1, "name": "hidden"}]


def test_checkpoint_alignment():
    assert diff(_file("torch.pt"), _file("legacy.bin"))["stats"] == {"same": 1}
    rows = diff(_file("before.safetensors"), _file("after.safetensors"))["layers"]
    by_name = {v["name"]: v for v in rows}
    assert by_name["layer.weight"]["relative_l2"] == 1
    assert by_name["after"]["status"] == "added"
    assert by_name["before"]["status"] == "removed"
    assert by_name["bias"]["shape_changed"]


def test_zero_norm_and_dtype(tmp_path):
    a = _save(tmp_path / "a.safetensors", x=np.zeros(3))
    b = _save(tmp_path / "b.safetensors", x=np.zeros(3, dtype="f4"))
    assert diff(a, a)["layers"][0]["relative_l2"] == 0
    assert diff(a, b)["layers"][0]["dtype_changed"]
    _save(b, x=np.ones(3))
    row = diff(a, b)["layers"][0]
    assert row["relative_l2"] is None
    assert row["status"] == "changed"


def test_nonfinite_and_limits(tmp_path):
    p = _save(tmp_path / "m.safetensors", v=np.array([0.0, np.inf, np.nan, -np.inf]))
    report = _inspect(p)
    stats = report["structure"]["layers"][0]["stats"]
    assert (stats["zeros"], stats["nan"], stats["inf"]) == (1, 1, 2)
    assert report["checks"][0]["status"] == "fail"
    assert diff(p, p)["layers"][0]["status"] == "partial"
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError):
        probe(p)
    _save(p, v=np.arange(100000, dtype=float))
    a = _inspect(p)
    assert a["coverage"]["values"]["processed"] == 16384
    assert a["checks"][0]["status"] == "unknown"
    assert _inspect(p)["structure"] == a["structure"]
    full = _inspect(p, full=True)
    stats = full["structure"]["layers"][0]["stats"]
    assert stats["mean"] == pytest.approx(49999.5) and stats["coverage"]["complete"]
    assert not stats["distribution"]["complete"]


def test_index_and_layer_selection(tmp_path):
    p = _save(
        tmp_path / "model.safetensors",
        **{"a.0": np.zeros(1), "a.1": np.zeros(3), "b": np.ones(2)},
    )
    report = _inspect(p, output=tmp_path, select="a")
    assert [v["name"] for v in report["structure"]["layers"]] == ["a.0", "a.1"]
    assert len(report["sidecars"]) == 2
    first = page(tmp_path, "layers", sort="params", descending=True, limit=1)
    assert first["items"][0]["name"] == "a.1"
    following = page(
        tmp_path,
        "layers",
        sort="params",
        descending=True,
        cursor=first["next"],
        limit=1,
    )
    assert following["items"][0]["name"] == "b"
    assert page(tmp_path, "layers", q="a.", selected="a.0")["selected"]["params"] == 1
    assert page(tmp_path, "files")["items"][0]["path"] == p.name


def test_no_execution(tmp_path):
    marker = tmp_path / "executed"

    class Marker:
        def __reduce__(self):
            return Path.touch, (marker,)

    p = tmp_path / "inert.pkl"
    p.write_bytes(pickle.dumps(Marker()))
    assert _inspect(p)["structure"]["safe_mode"]
    assert not marker.exists()
    assert _inspect(_file("sklearn.pkl"))["structure"]["steps"] == ["scaler", "head"]
    with zipfile.ZipFile(tmp_path / "oversized.pt", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("payload/data.pkl", b"X" * (1024**2 + 1))
    with pytest.raises(ValueError, match="budget"):
        probe(tmp_path / "oversized.pt")


def test_shards_are_scoped(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    p = _save(folder / "w.safetensors", x=np.ones(2))
    link = folder / "link.safetensors"
    link.symlink_to(p)
    idx = folder / "model.safetensors.index.json"
    for name in ("../w.safetensors", link.name, str(p.absolute())):
        idx.write_text(json.dumps({"weight_map": {"x": name}}))
        with pytest.raises(ValueError):
            inspect(folder, probe(p))
    idx.write_text(json.dumps({"weight_map": {"unknown": p.name}}))
    with pytest.raises(ValueError, match="Unexpected tensor"):
        inspect(folder, probe(p))


def test_external_files(tmp_path):
    folder = tmp_path / "model"
    shutil.copytree(_file("external"), folder)
    file = folder / "model.onnx"
    assert (
        "Select the model folder" in _inspect(file)["structure"]["layers"][0]["reason"]
    )
    data = folder / "data.bin"
    data.rename(tmp_path / "data.bin")
    data.symlink_to(tmp_path / "data.bin")
    assert "Symbolic" in _inspect(folder)["structure"]["layers"][0]["reason"]
    file.write_bytes(file.read_bytes().replace(b"data.bin", b"../x.bin"))
    with pytest.raises(ValueError, match="leaves"):
        probe(file)


def test_checks_and_confirmation(tmp_path):
    p = _save(tmp_path / "w.safetensors", x=np.ones(2))
    model = _inspect(p)
    data = model | {
        "kind": "dataset",
        "spec": {
            "modalities": ["image"],
            "dimensions": [{"width": 48, "height": 32, "channels": 3}],
            "classes": ["car", "bus"],
        },
        "checks": [],
    }
    model["spec"]["declared"] = {
        "input_modality": "image",
        "inputs": [{"shape": [1, 3, 32, 48]}],
        "classes": ["car", "bus"],
    }
    assert check(model, data)["status"] == "unknown"
    data["spec"]["confirmed"] = {"classes": ["car", "bus"]}
    assert check(model, data)["status"] == "pass"
    data["spec"]["confirmed"]["classes"].reverse()
    assert check(model, data)["status"] == "fail"
    data["spec"]["dimensions"][0]["height"] = 64
    results = check(model, data)["checks"]
    assert any(
        v["name"] == "Input dimensions" and v["status"] == "fail" for v in results
    )


def test_columns_and_vocab():
    model = _inspect(_file("trees.json"))
    data = probe(_file("tiny.tsv"))
    data["spec"] = {"modalities": ["tabular"], "fields": [{"name": "x"}, {"name": "y"}]}
    assert check(model, data)["status"] == "pass"
    data["spec"]["fields"].pop()
    assert any(
        c["name"] == "Input width" and c["status"] == "fail"
        for c in check(model, data)["checks"]
    )
    assert check(model, data)["status"] == "fail"
    model = _inspect(_file("hf"))
    data["spec"] = {"modalities": ["text"]}
    assert check(model, data)["status"] == "unknown"
    model["spec"]["measured"]["max_token_id"] = 2
    assert check(model, data)["status"] == "fail"


def test_joblib_and_lightgbm(tmp_path):
    import zlib

    from molalens import inspect as read

    file = tmp_path / "model.joblib"
    file.write_bytes(zlib.compress(pickle.dumps({"steps": [("scale", None)]})))
    report = read(file)
    assert report["structure"]["steps"] == ["scale"]
    assert report["structure"]["safe_mode"]
    tree = tmp_path / "model.txt"
    tree.write_text(
        "tree\nversion=v4\nmax_feature_idx=1\nobjective=binary sigmoid:1\nfeature_names=x y\ntree_sizes=2 3\n\nTree=0\n"
    )
    report = read(tree)
    assert report["structure"]["trees"] == 2
    assert report["spec"]["declared"]["columns"] == ["x", "y"]


def test_torchscript_nested_module_names(tmp_path):
    # Only data.pkl from a traced Sequential of two Sequential(Linear(1, 1)) modules.
    metadata = Path(__file__).with_name("torchscript-state.bin")
    file = tmp_path / "blocks.pt"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("archive/data.pkl", metadata.read_bytes())
        for i in range(4):
            archive.writestr(f"archive/data/{i}", np.float32(i).tobytes())
    layers = _inspect(file)["structure"]["layers"]
    assert {layer["name"]: layer["stats"]["mean"] for layer in layers} == {
        "0.0.weight": 0.0,
        "0.0.bias": 1.0,
        "1.0.weight": 2.0,
        "1.0.bias": 3.0,
    }


def test_torch_export(tmp_path):
    torch = pytest.importorskip("torch")
    from molalens import inspect as read

    file = tmp_path / "model.pt2"
    module = torch.nn.Sequential(
        torch.nn.Linear(8, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2)
    )
    torch.export.save(torch.export.export(module, (torch.ones((1, 8)),)), file)
    report = read(file)
    assert report["structure"]["format"] == "torch-export"
    assert len(report["structure"]["edges"]) == 2
    assert "stack_trace" not in json.dumps(report)
    if report["structure"]["layers"]:
        assert report["stats"]["params"] == 35
        assert report["coverage"]["values"]["complete"]


def test_safetensors_ranges_above_four_gib(tmp_path):
    from types import SimpleNamespace

    from molalens.ranges import inspect_ranges

    path = tmp_path / "weights.safetensors"
    span = 2**32
    header = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [span // 4], "data_offsets": [0, span]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [span, span + 8]},
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    with path.open("wb") as stream:
        stream.write(len(header).to_bytes(8, "little"))
        stream.write(header)
        stream.seek(span, 1)
        stream.write(np.array([1.0, 3.0], dtype="<f4").tobytes())
    size = path.stat().st_size
    calls = []

    def read(index, start, length):
        assert index == 0 and 0 <= start < start + length <= size
        assert length <= 4096
        calls.append((start, length))
        with path.open("rb") as stream:
            stream.seek(start)
            return stream.read(length)

    args = [path.name], [SimpleNamespace(size=size)], read
    output = tmp_path / "index"
    report = inspect_ranges(*args, budget=70_000, requests=19, output=output)
    assert len(calls) == 19 and sum(length for _, length in calls) < 70_000
    assert calls[-1] == (size - 8, 8)
    assert report["structure"] == _inspect(path)["structure"]
    assert report["coverage"]["values"]["processed"] == 16_386
    assert not report["coverage"]["values"]["complete"]
    assert report["checks"][-1]["status"] == "unknown"
    rows = page(output, "layers", sort="name")["items"]
    assert rows[0]["stats"]["zeros"] == 16_384
    assert rows[1]["stats"]["mean"] == 2

    for budget, requests in [(256, 19), (70_000, 3)]:
        calls.clear()
        report = inspect_ranges(*args, budget=budget, requests=requests)
        assert len(calls) == 3 and sum(length for _, length in calls) <= budget
        assert "budget" in report["structure"]["layers"][0]["reason"]
        assert report["coverage"]["values"]["processed"] == 2


def test_native_diff_across_chunk_boundary_and_strided_torch(tmp_path):
    from molalens._tensors import measure, resolve

    x = np.zeros(65539, dtype="f4")
    x[0] = 3
    x[-1] = 4
    y = x.astype("f8")
    y[-1] = 0
    before = _save(tmp_path / "before.safetensors", x=x)
    after = _save(tmp_path / "after.safetensors", x=y)
    row = diff(before, after)["layers"][0]
    assert row["relative_l2"] == pytest.approx(0.8)
    assert row["coverage"]["processed"] == x.size
    assert row["dtype_changed"]
    assert row["status"] == "changed"

    data = tmp_path / "data.bin"
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("weights/data/x", np.arange(12, dtype="<f4").tobytes())
    layer = {
        "shape": [4, 3],
        "stride": [1, 4],
        "dtype": "float32",
        "storage": "x",
        "storage_offset": 0,
        "storage_elements": 12,
    }
    info = {
        "layers": [layer | {"name": "weight"}],
        "members": [
            {
                "path": "weights/data/x",
                "local_header": 0,
                "compressed": 48,
                "length": 48,
                "method": 0,
            }
        ],
    }
    _, tensors = resolve(data, data.name, data.stat().st_size, info, False, None)
    ref = tensors["weight"]
    assert measure(ref, True, 42)["mean"] == 5.5
    [chunk] = ref.chunks(False, 42)
    assert np.frombuffer(chunk, dtype="<f4").tolist() == [
        0,
        4,
        8,
        1,
        5,
        9,
        2,
        6,
        10,
        3,
        7,
        11,
    ]


def test_half_precision_and_chunk_limits():
    from moladata._data import TensorDistance, TensorStats

    values = np.arange(65536, dtype="<u2").view("<f2")
    stats = TensorStats(42)
    stats.add("F16", values.tobytes())
    result = json.loads(stats.result(len(values)))
    assert result["finite"] == int(np.isfinite(values).sum())
    assert result["nan"] == int(np.isnan(values).sum())
    assert result["inf"] == 2 and result["zeros"] == 2
    assert result["min"] == -65504 and result["max"] == 65504
    assert sum(result["histogram"]["counts"]) == 16384
    with pytest.raises(ValueError):
        stats.add("F16", values.tobytes() + b"\0\0")
    with pytest.raises(ValueError):
        TensorDistance().pair("F32", b"\0" * 4, "F64", b"\0" * 16)


def _remote(files, budget, requests, output=None):
    from types import SimpleNamespace

    from molalens.ranges import inspect_ranges

    calls = []

    def read(index, start, length):
        file = files[index]
        assert len(calls) < requests
        assert 0 < length <= 2 * 1024**2
        assert start + length <= file.stat().st_size
        assert sum(size for _, _, size in calls) + length <= budget
        calls.append((file.name, start, length))
        with file.open("rb") as stream:
            stream.seek(start)
            return stream.read(length)

    report = inspect_ranges(
        [file.name for file in files],
        [SimpleNamespace(size=file.stat().st_size) for file in files],
        read,
        budget=budget,
        requests=requests,
        output=output,
    )
    return validate_report(report), calls


def test_large_hf_shards_share_one_budget_and_inventory(tmp_path):
    import molalens

    folder = tmp_path / "hf"
    shutil.copytree(_file("hf"), folder)
    first = folder / "part1.safetensors"
    span = 2**33
    header = json.dumps(
        {"a": {"dtype": "F32", "shape": [span // 4], "data_offsets": [0, span]}}
    ).encode()
    with first.open("wb") as stream:
        stream.write(len(header).to_bytes(8, "little"))
        stream.write(header)
        stream.truncate(stream.tell() + span)
    files = sorted(folder.iterdir())
    output = tmp_path / "index"
    report, calls = _remote(files, 70_000, 32, output)
    local = molalens.inspect(folder)
    for field in ("structure", "coverage", "spec", "stats", "checks", "warnings"):
        assert report[field] == local[field], field
    assert report["source"]["probe_sha256"] == local["source"]["probe_sha256"]
    assert report["stats"]["tensors"] == 2
    assert report["structure"]["layers"][1]["stats"]["mean"] == 5.5
    assert report["spec"]["measured"]["max_token_id"] == 1
    assert len(calls) == len(set(calls))
    assert page(output, "files")["count"] == len(files)
    assert page(output, "layers")["count"] == 2
    limited, calls = _remote(files, 2048, 24)
    assert "budget" in limited["structure"]["layers"][0]["reason"]
    assert limited["coverage"]["values"]["processed"] == 12
    assert not limited["coverage"]["values"]["complete"]
    assert all(offset < 2048 for _, offset, _ in calls)
    index = folder / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "../part1.safetensors"}}))
    with pytest.raises(ValueError, match="selected inventory"):
        _remote(files, 4096, 32)


def test_large_gguf_ieee_and_quantized_weight_ranges(tmp_path):
    import struct

    file = tmp_path / "stats.gguf"
    span = 2**33
    for encoding in (0, 1, 30, 2):
        header = b"GGUF" + struct.pack("<IQQQ", 3, 1, 0, 1) + b"x"
        header += struct.pack("<IQIQ", 1, span // 4, encoding, 0)
        with file.open("wb") as stream:
            stream.write(header)
            stream.truncate(64 + span)
        report, calls = _remote([file], 3 * 1024**2, 18)
        local = _inspect(file)
        for field in ("structure", "coverage", "checks", "stats"):
            assert report[field] == local[field], field
        [layer] = report["structure"]["layers"]
        if encoding == 2:
            assert len(calls) == 2 and "Unsupported" in layer["reason"]
        else:
            assert layer["stats"]["zeros"] == 16384
            assert len(calls) == 18
            assert max(offset for _, offset, _ in calls) > 2**31


def test_torch_zip_late_members_and_local_name_mismatch(tmp_path):
    source = _file("torch.pt")
    path = tmp_path / "weights.pt"
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(path, "w") as archive:
        for i in range(35):
            archive.writestr(f"torch/meta/{i}", b"entry")
        for member in src.namelist():
            archive.writestr(member, src.read(member))
    info = probe(path)["structure"]
    data = next(m for m in info["members"] if "/data/" in m["path"])
    assert "offset" not in data
    assert _inspect(path)["structure"]["layers"][0]["stats"]["mean"] == 5.5
    with path.open("r+b") as stream:
        stream.seek(data["local_header"] + 30 + len(data["path"].encode()) - 1)
        stream.write(b"z")
    [layer] = _inspect(path)["structure"]["layers"]
    assert layer["reason"] == "Invalid ZIP local header"
    assert "stats" not in layer


@pytest.mark.parametrize("invalid", ["byteorder", "compression"])
def test_torch_unreadable_storage_is_explicit(tmp_path, invalid):
    path = tmp_path / "weights.pt"
    with (
        zipfile.ZipFile(_file("torch.pt")) as src,
        zipfile.ZipFile(path, "w") as archive,
    ):
        for member in src.namelist():
            data = src.read(member)
            if invalid == "byteorder" and member.endswith("/byteorder"):
                data = b"big"
            compressed = invalid == "compression" and "/data/" in member
            archive.writestr(
                member,
                data,
                compress_type=zipfile.ZIP_DEFLATED
                if compressed
                else zipfile.ZIP_STORED,
            )
    report = _inspect(path)
    [layer] = report["structure"]["layers"]
    assert layer["reason"] == (
        "Unsupported tensor byte order"
        if invalid == "byteorder"
        else "Missing or compressed Torch storage"
    )
    assert report["coverage"]["values"]["processed"] == 0
    assert report["checks"][0]["status"] == "unknown"


def test_real_torch_strided_views_and_offsets(tmp_path):
    torch = pytest.importorskip("torch")
    base = torch.arange(48, dtype=torch.float32).reshape(6, 8)
    view = base[1:4, 1:7].T
    before = tmp_path / "view.pt"
    after = tmp_path / "copy.pt"
    torch.save({"weight": view}, before)
    torch.save({"weight": view.contiguous()}, after)
    assert diff(before, after)["layers"][0]["relative_l2"] == 0
    report = _inspect(before)
    assert report["structure"]["layers"][0]["stats"]["mean"] == float(view.mean())


def test_private_tensor_names_keep_distinct_index_keys(tmp_path):
    from molalens import inspect as inspect_model

    source = _save(
        tmp_path / "weights.safetensors",
        **{f"/blocks.{i}/weight": np.array([i], dtype="float32") for i in range(2)},
    )
    target = tmp_path / "index"
    report = inspect_model(source, output=target)
    layers = report["structure"]["layers"]
    assert [row["name"] for row in layers] == ["[redacted]"] * 2
    assert len({row["id"] for row in layers}) == 2
    for layer in layers:
        result = page(target, "layers", selected=layer["id"])
        assert "/blocks." not in json.dumps(result)
        assert result["selected"]["id"] == layer["id"]
        assert result["selected"]["stats"]["mean"] == layer["stats"]["mean"]
