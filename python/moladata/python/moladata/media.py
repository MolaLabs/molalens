"""Local image records and bounded raster decoding."""

import io
import json
from base64 import b64encode
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .sources import IMAGE_SUFFIXES, read


def records(source, fields, batch_size, csv_types):
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES:
            if len(fields) != 1:
                raise ValueError("Use a manifest to link images to masks or text")
            paths = path.rglob("*") if path.is_dir() else [path]
            for file in paths:
                if file.suffix.lower() in IMAGE_SUFFIXES and file.is_file():
                    yield {fields[0]: file.absolute()}
            return
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
            return
    elif isinstance(source, Mapping):
        subset = {key: source[key] for key in fields}
        if len({len(v) for v in subset.values()}) != 1:
            raise ValueError("Columns must have equal lengths")
        for values in zip(*subset.values()):
            yield dict(zip(fields, values))
        return
    elif not any(hasattr(source, k) for k in ("schema", "iloc", "__arrow_c_stream__")):
        yield from source
        return
    # Embedded image bytes can dominate an Arrow batch.
    for batch in read(source, fields, min(batch_size, 64), csv_types):
        for i in range(len(batch)):
            yield {name: col[i].as_py() for name, col in zip(batch.schema.names, batch.columns)}


def decode(value, root, limit, *, mask=False):
    if isinstance(value, Mapping):
        value = value.get("bytes") if value.get("bytes") is not None else value.get("path")
    if value is None or isinstance(value, str) and not value.strip():
        raise FileNotFoundError
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, np.ndarray):
        if value.ndim < 2 or not all(value.shape[:2]):
            raise ValueError("Invalid raster dimensions")
        if value.shape[0] * value.shape[1] > limit:
            raise OverflowError
        if mask and value.ndim == 2 and value.dtype.kind in "iu" and value.dtype.itemsize > 2:
            if value.min() < 0 or value.max() > 65535:
                raise ValueError("Invalid class ID")
            value = value.astype(np.uint16)
        image = Image.fromarray(value)
    else:
        if isinstance(value, (bytes, bytearray, memoryview)):
            source = io.BytesIO(value)
        else:
            source = (root / Path(value)).resolve()
            if not source.is_relative_to(root):
                raise PermissionError("Reference outside media root")
        image = Image.open(source, formats=["PNG", "JPEG", "TIFF", "BMP", "WEBP", "GIF"])
    try:
        if not image.width or not image.height:
            raise ValueError("Empty image")
        if image.width * image.height > limit:
            raise OverflowError
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected one frame")
        if mask and image.mode not in ("1", "L", "P", "I", "I;16", "I;16B", "I;16L"):
            raise ValueError("Use a single class ID per pixel")
        fmt = image.format or "memory"
        original = image.mode
        out = ImageOps.exif_transpose(image)
        out.load()
        return out, fmt, original
    finally:
        if image is not value:
            image.close()


def load(value, root, limit, issues, kind):
    try:
        return decode(value, root, limit, mask=kind == "mask")
    except FileNotFoundError:
        reason = "missing"
    except PermissionError:
        reason = "blocked"
    except (OverflowError, Image.DecompressionBombError):
        reason = "oversized"
    except (ValueError, TypeError, OSError, SyntaxError, KeyError, RuntimeError):
        reason = "unreadable"
    issues.append(f"{reason} {kind}")
    return None, None, None


def encode(image, fmt):
    buf = io.BytesIO()
    image.save(buf, format=fmt, quality=87)
    return f"data:image/{fmt.lower()};base64," + b64encode(buf.getvalue()).decode("ascii")


def thumb(image, size):
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return encode(image, "JPEG"), image.size


COLORS = [
    "#7ebaff",
    "#ada0ff",
    "#50dacc",
    "#ffb65c",
    "#ff859c",
    "#93dc7a",
    "#cfa5ff",
    "#ebcb65",
    "#73dcff",
    "#dd97c9",
]


def color(label):
    return (
        COLORS[label % len(COLORS)]
        if label < len(COLORS)
        else f"#{(label * 11400714819323198485 >> 8) & 0xFFFFFF:06x}"
    )


def mask_thumb(ids, size):
    source = Image.fromarray(ids).resize(size, Image.Resampling.NEAREST)
    labels = np.asarray(source)
    palette = np.zeros((int(labels.max()) + 1, 3), dtype=np.uint8)
    for k in np.unique(labels):
        palette[k] = list(bytes.fromhex(color(int(k))[1:]))
    return encode(Image.fromarray(palette[labels]), "PNG")
