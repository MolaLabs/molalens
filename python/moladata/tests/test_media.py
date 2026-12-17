import io
import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from moladata import Dataset, VisionProfile
from PIL import Image


def png(a):
    s = io.BytesIO()
    Image.fromarray(a).save(s, format="PNG")
    return s.getvalue()


@pytest.fixture
def rgb():
    return np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [0, 0, 0]]], np.uint8)


def test_channels_and_preview(rgb, tmp_path):
    p = Dataset({"photo": [rgb, png(rgb)]}).profile(image="photo", previews=1)
    assert isinstance(p, VisionProfile)
    assert p.rows == p.images["readable"] == 2
    assert sum(p.images["brightness"]) == 8
    for i, channel in enumerate(p.images["channels"]):
        assert channel["mean"] == rgb[:, :, i].mean()
        assert channel["std"] == pytest.approx(rgb[:, :, i].std())
    assert len(p.examples) == 1
    assert "data:image/jpeg;base64," in p.export(tmp_path / "p.html").read_text()
    assert "data:image/" not in p.export(tmp_path / "p.json").read_text()
    assert "Readable images" in str(p)


def test_folder_and_limit(tmp_path, rgb):
    (tmp_path / "a.png").write_bytes(png(rgb))
    (tmp_path / "b.jpg").write_bytes(b"corrupt")
    p = Dataset(tmp_path).profile()
    assert p.rows == 2 and p.images["readable"] == 1 and not p.examples
    assert p.quality["counts"] == {"unreadable image": 1}
    assert Dataset(tmp_path / "a.png").profile(max_pixels=3).quality["counts"] == {"oversized image": 1}


@pytest.mark.parametrize("ext", ["csv", "jsonl", "parquet"])
def test_manifest(tmp_path, rgb, ext):
    (tmp_path / "a.png").write_bytes(png(rgb))
    (tmp_path / "m.png").write_bytes(png(np.array([[0, 1], [0, 1]], dtype=np.uint8)))
    path = tmp_path / f"d.{ext}"
    row = {"image": "a.png", "label": "m.png", "caption": "Hi", "uid": "abcdef"}
    if ext == "csv":
        path.write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n")
    elif ext == "jsonl":
        path.write_text(json.dumps(row) + "\n")
    else:
        pq.write_table(pa.Table.from_pylist([row]), path)
    p = Dataset(path).profile(
        mask="label", caption="caption", id="uid", previews=1, classes={1: "road"}, background=0
    )
    assert p.examples[0]["id"] == "abcdef"
    assert p.masks["classes"][1]["share"] == 0.5
    assert p.images["pixels"] == p.masks["pixels"] == 4
    assert p.language["complete"] == 1 and p.quality["flagged"] == 0
    assert "data:image/png;base64" in p._repr_html_()


def test_mask_issues(rgb):
    rows = [
        {"image": rgb, "mask": m}
        for m in [
            np.zeros((2, 2), np.uint8),
            np.ones((3, 4), np.uint8),
            None,
            rgb,
            np.array([[0, 500], [500, 0]], np.uint16),
        ]
    ]
    p = Dataset(rows).profile(mask="mask", classes={0: "background"}, background=0, previews=5)
    assert p.masks["aligned"] == 2 and p.masks["pixels"] == 8
    assert p.masks["classes"][-1]["id"] == 500 and p.masks["classes"][-1]["share"] == 0.25
    assert p.quality["counts"] == {
        "empty mask": 1,
        "size mismatch": 1,
        "missing mask": 1,
        "unreadable mask": 1,
        "unknown class": 1,
    }
    assert "mask" not in p.examples[1] and "Mask 4 × 3" in p._html()
    assert "Mask unavailable" in p._html()


def test_palette_and_unpaired():
    m = Image.new("P", (20, 20), 26)
    p = Dataset([{"image": Image.new("RGB", (20, 20)), "mask": m}, {"image": None, "mask": m}]).profile(
        mask="mask"
    )
    assert p.masks["classes"][0]["id"] == 26 and p.masks["classes"][0]["pixels"] == 400
    assert p.quality["counts"] == {"unpaired mask": 1, "missing image": 1}
    assert m.getpixel((0, 0)) == 26


def test_language(rgb):
    ok = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Which?"}]},
        {"role": "assistant", "content": "Tree"},
    ]
    msgs = [ok, ok + ok, ok[:1], [], [{"role": "assistant", "content": "No"}]]
    p = Dataset({"image": [rgb] * 5, "chat": msgs}).profile(messages="chat", previews=3)
    assert p.language["complete"] == 2
    assert p.language["turns"]["max"] == 4
    assert p.language["prompt"]["mean"] == 6
    assert p.quality["flagged"] == 3
    assert p.quality["counts"]["missing answer"] == 1


def test_independent_coverage(rgb):
    p = Dataset(
        [
            {"image": rgb, "m": None, "q": "Hi", "a": "Yes"},
            {"image": rgb, "m": np.ones((2, 2), dtype=np.uint8), "q": "Hi", "a": " "},
        ]
    ).profile(mask="m", prompt="q", answer="a")
    assert p.language["complete"] == 1 and p.masks["aligned"] == 1 and p.quality["flagged"] == 2
    assert p.language["roles"] == {"user": 2, "assistant": 1}


def test_paths_and_escaping(tmp_path, rgb):
    root = tmp_path / "allowed"
    root.mkdir()
    (tmp_path / "secret.png").write_bytes(png(rgb))
    p = Dataset(
        [{"image": "../secret.png", "q": "<script>alert(1)</script>", "a": "<br>"}], name="<svg>"
    ).profile(prompt="q", answer="a", previews=1, root=root)
    assert p.quality["counts"] == {"blocked image": 1}
    assert "<svg>" not in p._html() and "<script>alert" not in p._html()
    assert "alert" not in json.dumps(p.to_dict())


def test_reservoir(rgb):
    def generate():
        return Dataset({"image": rgb} for _ in range(50)).profile(image="image", previews=4, seed=1)

    first = generate()
    assert first.rows == 50 and len(first.examples) == 4
    assert first.data["preview_rows"] == generate().data["preview_rows"]
    assert max(first.data["preview_rows"]) > 4


def test_cli(tmp_path, rgb):
    (tmp_path / "a.png").write_bytes(png(rgb))
    out = tmp_path / "vision.json"
    subprocess.run(
        [sys.executable, "-m", "moladata", str(tmp_path), "--previews", "1", "-o", str(out)], check=True
    )
    assert json.loads(out.read_text())["images"]["pixels"] == 4


def test_errors():
    for kwargs in ({"previews": 65}, {"prompt": "question"}, {"mask": "m", "classes": {70000: "no"}}):
        with pytest.raises(ValueError):
            Dataset([]).profile(**kwargs)
