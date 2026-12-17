import io
import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from molamodel import MolaModel
from PIL import Image
from safetensors.numpy import save as tensors

from record import save
from server import LIMIT, Handler, catalog, process


def upload(folder, content, filename="sample.csv", **params):
    return process(
        folder, io.BytesIO(content), len(content), {"file": filename, **params}
    )


def test_upload(tmp_path):
    csv = b"amount,flag,split\n3,true,train\n5,false,test\n12,,train\n"
    options = {"target": "flag", "positive": "true", "split": "split", "sample": "yes"}
    key = upload(tmp_path, csv, **options)
    report = json.loads((tmp_path / key / "mola.json").read_bytes())
    assert len(report["examples"]) == 3
    assert report["labels"]["missing"] == 1 and report["labels"]["rate"] == 0.5
    assert upload(tmp_path, csv, **options) == key
    with pytest.raises(ValueError, match="Unknown column"):
        upload(tmp_path, csv, target="unknown")
    assert len(catalog(tmp_path)) == 1
    second = upload(tmp_path, csv + b"4,true,test\n")
    assert "examples" not in json.loads((tmp_path / second / "mola.json").read_bytes())
    assert [row["version"] for row in catalog(tmp_path)] == [2, 1]
    assert not list(tmp_path.rglob("*.csv"))


def test_reject(tmp_path):
    with pytest.raises(ValueError):
        upload(tmp_path, b"<script>bad</script>", "bad.html")
    with pytest.raises(ValueError):
        upload(tmp_path, b'{"schema":999}', "bad.json")
    with pytest.raises(ValueError):
        process(tmp_path, io.BytesIO(), LIMIT + 1, {"file": "large.csv"})
    assert not catalog(tmp_path)


def test_image(tmp_path):
    f = io.BytesIO()
    Image.new("RGB", (50, 40), (120, 60, 45)).save(f, format="PNG")
    key = upload(tmp_path, f.getvalue(), "test.png", sample="yes")
    d = json.loads((tmp_path / key / "mola.json").read_bytes())
    assert d["examples"][0]["width"] == 50


def test_weights(tmp_path):
    key = upload(
        tmp_path,
        tensors({"feature": np.arange(12, dtype="float32")}),
        "net.safetensors",
    )
    data = json.loads((tmp_path / key / "mola.json").read_bytes())
    assert data["rows"][0]["mean"] == 5.5
    assert sum(data["values"]["feature"]["counts"]) == 12


def test_python(tmp_path):
    model = MolaModel({"a": np.arange(32, dtype=np.float32)})
    for _ in range(2):
        save("Net", model.weights(bins=16), library=tmp_path)
    assert len(catalog(tmp_path)) == 1
    assert "view.html" in catalog(tmp_path)[0]["files"]


def test_loopback(tmp_path):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.root = tmp_path
        server.authority = "127.0.0.1:" + str(server.server_port)
        base = "http://" + server.authority
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = base + "/api/import?file=sample.csv"
            with pytest.raises(HTTPError) as err:
                urlopen(Request(url, data=b"a\n1\n"), timeout=5)
            assert err.value.code == 403
            with urlopen(
                Request(
                    url, data=b"a\n1\n", headers={"Origin": base, "X-Mola-Import": "1"}
                ),
                timeout=10,
            ) as reply:
                key = json.load(reply)["id"]
            with urlopen(base + "/files/" + key + "/mola.json", timeout=5) as reply:
                assert json.load(reply)["rows"] == 1
            with pytest.raises(HTTPError) as err:
                urlopen(base + "/files/" + key + "/meta.json", timeout=5)
            assert err.value.code == 404
        finally:
            server.shutdown()
            thread.join()


def test_xyz(tmp_path):
    xyz = np.column_stack([np.arange(20019), np.ones(20019), np.zeros(20019)])
    buf = io.BytesIO()
    np.savetxt(buf, xyz)
    k = upload(tmp_path, buf.getvalue(), "cloud.xyz", sample="yes")
    d = json.loads((tmp_path / k / "mola.json").read_bytes())
    assert len(d["media"]["xyz"]) == 20000
    assert d["columns"]["X"]["max"] == 20018
    assert d["measurements"]["points"] == 20019


def test_sound(tmp_path):
    import wave

    wav = io.BytesIO()
    with wave.open(wav, "wb") as w:
        w.setparams((2, 2, 8000, 0, "NONE", ""))
        w.writeframes(np.full((8000 * 31, 2), 16384, dtype="<i2").tobytes())
    for enabled in (False, True):
        k = upload(tmp_path, wav.getvalue(), "two.wav", sample="yes" if enabled else "")
        data = json.loads((tmp_path / k / "mola.json").read_bytes())
        assert data["measurements"]["duration_s"] == 31
        assert data["columns"]["Channel 2"]["rms"] == 0.5
        assert ("media" in data) == enabled
        if enabled:
            assert data["measurements"]["preview_s"] == 30
            assert len(data["media"]["waveform"]) == 720


def test_video(tmp_path):
    import subprocess

    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=12:duration=5",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    k = upload(tmp_path, path.read_bytes(), "clip.mp4", sample="yes")
    data = json.loads((tmp_path / k / "mola.json").read_bytes())
    assert data["rows"] == 60
    assert data["measurements"]["average_fps"] == 12
    assert len(data["media"]["frames"]) == 48


def test_onnx(tmp_path):
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    node = helper.make_node("Relu", ["x"], ["y"], name="relu")
    graph = helper.make_graph([node], "test", [x], [y])
    data = helper.make_model(graph).SerializeToString()
    k = upload(tmp_path, data, "tiny.onnx")
    assert (tmp_path / k / "view.html").is_file()
    assert catalog(tmp_path)[0]["panels"] == ["Graph"]


def test_attention_round_trip(tmp_path):
    from pathlib import Path

    src = Path(__file__).parent / "library/qwen/heads.npz"
    key = upload(tmp_path, src.read_bytes(), "qwen.npz")
    saved = tmp_path / key
    assert np.array_equal(
        np.load(src)["attention"], np.load(saved / "heads.npz")["attention"]
    )
    assert "Download CSV" in (saved / "view.html").read_text()
    assert catalog(tmp_path)[0]["panels"] == ["Attention heads"]
    fake = io.BytesIO()
    np.savez(
        fake,
        attention=np.array([None], dtype=object),
        layers=np.array([0]),
        heads=np.array([0]),
    )
    with pytest.raises(ValueError):
        upload(tmp_path, fake.getvalue(), "fake.npz")
