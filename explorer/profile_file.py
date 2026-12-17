"""Profile one uploaded file in a child process. No Python model loading."""

import json
import math
import sys
from pathlib import Path


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)[:512]


def read_report(data):
    if (
        not isinstance(data, dict)
        or data.get("schema") != 1
        or isinstance(data.get("schema"), bool)
    ):
        raise ValueError("Choose a schema 1 MolaData or MolaModel JSON report.")
    if isinstance(data.get("rows"), int) and (
        isinstance(data.get("columns"), dict)
        and data["columns"]
        or data.get("kind") == "vision"
        and isinstance(data.get("images"), dict)
    ):
        return "datasets"
    if (
        isinstance(data.get("rows"), list)
        and data["rows"]
        and all(isinstance(x, dict) for x in data["rows"])
        and isinstance(data.get("title"), str)
    ):
        return "models"
    raise ValueError("This report is missing its rows or columns.")


def attention(src, dest):
    import io
    from zipfile import BadZipFile, ZipFile

    import numpy as np
    from molamodel.language import AttentionReport

    try:
        with ZipFile(src) as z:
            if (
                sorted(z.namelist()) != ["attention.npy", "heads.npy", "layers.npy"]
                or sum(f.file_size for f in z.infolist()) > 18 * 1024**2
            ):
                raise ValueError(
                    "Choose a MolaModel attention archive up to 18 MiB unpacked."
                )
            arrays = []
            for name in ("attention.npy", "layers.npy", "heads.npy"):
                blob = io.BytesIO(z.read(name))
                if np.lib.format.read_magic(blob) != (1, 0):
                    raise ValueError("Unsupported NPY version.")
                shape, order, dtype = np.lib.format.read_array_header_1_0(blob)
                if (
                    dtype.kind not in "iuf"
                    or not all(0 < d <= 8192 for d in shape)
                    or math.prod(shape) * dtype.itemsize
                    != len(blob.getbuffer()) - blob.tell()
                ):
                    raise ValueError("Invalid attention array.")
                arrays.append(
                    np.frombuffer(blob.read(), dtype=dtype).reshape(
                        shape, order="F" if order else "C"
                    )
                )
    except BadZipFile as exc:
        raise ValueError("Choose a MolaModel attention archive.") from exc
    a, layers, heads = arrays
    if (
        a.ndim != 4
        or a.size > 4000000
        or max(a.shape[-2:]) > 128
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError(
            "Use up to 128 tokens and four million finite attention weights in [0, 1]."
        )
    for indices, count in zip((layers, heads), a.shape[:2]):
        if (
            indices.dtype.kind not in "iu"
            or indices.shape != (count,)
            or indices.min() < 0
            or indices.max() > 1000000
            or not np.array_equal(indices, np.arange(count) + int(indices[0]))
        ):
            raise ValueError("Invalid layer or head indices.")
    rows = [
        {
            "name": "Layer " + str(layer),
            "mean": float(matrix.mean()),
            "peak": float(matrix.max()),
        }
        for layer, matrix in zip(layers, a)
    ]
    report = AttentionReport(
        "Self-attention",
        rows,
        {
            "layer": int(layers[0]),
            "head": int(heads[0]),
            "layers": len(layers),
            "heads": len(heads),
            "queries": a.shape[2],
            "keys": a.shape[3],
        },
        a.astype("float32"),
    )
    report.export(dest / "heads.npz")
    report.export(dest / "view.html")
    return {
        "schema": 1,
        "title": "Attention by layer",
        "details": report.details,
        "rows": rows,
    }


def profile(src, options, dest=None):
    if src.suffix == ".npz":
        return attention(src, dest)
    if src.suffix in {".wav", ".xyz", ".mp4"}:
        from media_profile import points, sound, video

        return {".wav": sound, ".mp4": video, ".xyz": points}[src.suffix](
            src, options.get("sample") == "yes"
        )
    if src.suffix == ".json":
        return json.loads(src.read_bytes())
    if src.suffix in {".onnx", ".safetensors"}:
        from molamodel import inspect_file

        report = inspect_file(src)
        if src.suffix == ".onnx" and dest is not None:
            report.export(dest / "view.html")
        if src.suffix == ".safetensors":
            from molamodel.weights import weights
            from safetensors import safe_open

            with safe_open(str(src), framework="numpy") as file:
                if all(row["dtype"] in {"F16", "F32", "F64"} for row in report.rows):
                    report = weights(
                        {key: file.get_tensor(key) for key in file.keys()},  # noqa: SIM118
                        bins=32,
                    )
        return report.to_dict()
    from moladata import Dataset
    from moladata.sources import read

    want_sample = options.get("sample") == "yes"
    if src.suffix in {".png", ".jpg", ".jpeg"}:
        from PIL import Image

        with Image.open(src) as im:
            if im.width * im.height > 20000000:
                raise ValueError("Images are limited to 20 megapixels.")
            result = Dataset([{"image": im.convert("RGB")}], name="Image").profile(
                image="image", previews=int(want_sample)
            )
        return result.to_dict() | {"examples": result.examples}
    positive = options.get("positive")
    if positive:
        try:
            positive = json.loads(positive)
        except ValueError:
            pass
    report = Dataset(src, name="Local dataset").profile(
        target=options.get("target"), positive=positive, split=options.get("split")
    )
    data = report.to_dict()
    if want_sample:
        sample = []
        for batch in read(src, None, 2048, None):
            for row in batch.slice(0, 200 - len(sample)).to_pylist():
                sample.append({k: scalar(v) for k, v in row.items()})
            if len(sample) >= 200:
                break
        data["examples"] = sample
        data["sampling"] = "First rows"
    return data


if __name__ == "__main__":
    try:
        data = profile(Path(sys.argv[1]), json.loads(sys.argv[3]), Path(sys.argv[2]))
        kind = read_report(data)
        encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        if len(encoded) > 16 * 1024**2:
            raise ValueError(
                "Report exceeds 16 MiB. Reduce the column count or disable examples."
            )
        (Path(sys.argv[2]) / "mola.json").write_bytes(encoded)
        print(kind)
    except (ValueError, TypeError, RuntimeError, ImportError, OSError) as exc:
        sys.exit(str(exc)[:260])
