"""Read oriented ImageFolder, CSV and COCO records without moving originals."""

import base64
import csv
import hashlib
import io
import json
import math
import os
import random
import threading
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from moladata.sources import IMAGE_SUFFIXES
from PIL import Image, ImageOps

from .index import sample

_MAX_BYTES = 32 * 1024 * 1024
_MAX_PIXELS = 20_000_000
_SPLITS = {"train", "test", "val", "valid", "validation", "training", "testing"}
_RENDER = threading.BoundedSemaphore(2)


def relative(name):
    value = PurePosixPath(str(name).replace("\\", "/"))
    if (
        value.is_absolute()
        or ".." in value.parts
        or not value.parts
        or ":" in value.parts[0]
        or "\x00" in str(value)
    ):
        raise ValueError("Path must stay within the selected source")
    return str(value)


def source(root, name):
    root = Path(root).resolve()
    path = root / relative(name)
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Image is unavailable in this source")
    return path


def _bytes(path):
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError("Image exceeds byte limit")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("Image exceeds byte limit")
    return data


def _open(data):
    im = Image.open(
        io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF"]
    )
    if im.width * im.height > _MAX_PIXELS:
        raise ValueError("Image exceeds pixel limit")
    im.load()
    return im


def _encode(im, full=False, mask=False):
    if not full:
        im.thumbnail(
            (256, 256), Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS
        )
    buf = io.BytesIO()
    im.convert("RGBA" if mask else "RGB").save(buf, "WEBP", lossless=mask, quality=82)
    return buf.getvalue()


def _uri(payload):
    return "data:image/webp;base64," + base64.b64encode(payload).decode("ascii")


def thumbnail(root, path, cache=None, full=False):
    """Render a WebP thumbnail from a selected source, or full resolution on request."""
    with _RENDER:
        root = Path(root)
        if root.is_file() and root.suffix.lower() == ".zip":
            with zipfile.ZipFile(root) as archive:
                data = _member(archive, relative(path))
        else:
            if root.is_file():
                if path != root.name:
                    raise ValueError("Choose the selected file")
                root = root.parent
            data = _bytes(source(root, path))
        if cache is not None:
            cache = Path(cache)
            key = (
                hashlib.sha256(data).hexdigest()
                + ("-full" if full else "-256")
                + "-v1.webp"
            )
            target = cache / key
            if target.is_file() and not target.is_symlink():
                return _bytes(target)
        encoded = _encode(ImageOps.exif_transpose(_open(data)), full)
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            pending = cache / uuid.uuid4().hex
            with pending.open("xb") as stream:
                stream.write(encoded)
            os.replace(pending, target)
        return encoded


def _member(archive, path):
    entry = archive.getinfo(path)
    if (
        entry.flag_bits & 1
        or entry.file_size > _MAX_BYTES
        or entry.compress_size > _MAX_BYTES
        or entry.compress_type not in (0, 8)
    ):
        raise ValueError("Encrypted or oversized archive member")
    with archive.open(entry) as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) != entry.file_size:
        raise ValueError("Truncated member")
    return data


def _runs(encoded):
    runs = []
    if not isinstance(encoded, str):
        if not isinstance(encoded, list):
            raise TypeError("Expected COCO mask counts")
        return encoded
    i = 0
    while i < len(encoded):
        value = bits = 0
        while True:
            if bits >= 35 or i >= len(encoded):
                raise ValueError("Invalid compressed run")
            byte = ord(encoded[i]) - 48
            i += 1
            if not 0 <= byte < 64:
                raise ValueError("Invalid compressed run")
            value |= (byte & 31) << bits
            bits += 5
            if not byte & 32:
                if byte & 16:
                    value -= 1 << bits
                break
        if len(runs) >= 3:
            value += runs[-2]
        runs.append(value)
        if len(runs) > 1_000_000:
            raise ValueError("Too many mask runs")
    return runs


def _mask(seg, w, h):
    if seg.get("size") != [h, w]:
        raise ValueError("Mask shape mismatch")
    runs = _runs(seg.get("counts"))
    if (
        len(runs) > 1_000_000
        or any(type(n) is not int or n < 0 for n in runs)
        or sum(runs) != w * h
    ):
        raise ValueError("Mask run length mismatch")
    bits = np.repeat(np.arange(len(runs), dtype=np.uint8) % 2, runs)
    return Image.fromarray(bits.reshape((h, w), order="F") * 135)


def _overlay(mask, orientation):
    if 2 <= orientation <= 8:
        method = (
            Image.Transpose.FLIP_LEFT_RIGHT,
            Image.Transpose.ROTATE_180,
            Image.Transpose.FLIP_TOP_BOTTOM,
            Image.Transpose.TRANSPOSE,
            Image.Transpose.ROTATE_270,
            Image.Transpose.TRANSVERSE,
            Image.Transpose.ROTATE_90,
        )[orientation - 2]
        mask = mask.transpose(method)
    mask.thumbnail((256, 256), Image.Resampling.NEAREST)
    canvas = Image.new("RGBA", mask.size, (55, 170, 255))
    canvas.putalpha(mask)
    return _uri(_encode(canvas, mask=True))


def _point(x, y, w, h, orientation):
    if not all(
        type(v) in (float, int) and math.isfinite(v) and 0 <= v <= end
        for v, end in ((x, w), (y, h))
    ):
        raise ValueError("Coordinates outside image")
    return (
        (x, y),
        (w - x, y),
        (w - x, h - y),
        (x, h - y),
        (y, x),
        (h - y, x),
        (h - y, w - x),
        (y, w - x),
    )[orientation - 1]


def _annotation(item, label, kind, geometry, extra):
    ann = {
        "schema_version": 1,
        "id": item["id"],
        "type": kind,
        "label": str(label),
        "coordinates": "oriented pixels, top left",
        "geometry": geometry,
        "extra": extra,
    }
    if "score" in extra:
        score = extra["score"]
        if type(score) not in (float, int) or not 0 <= score <= 1:
            raise ValueError("Invalid confidence")
        ann.update(score=score, model_version=extra.get("model_version"))
    item["annotations"].append(ann)


def _coco(item, label, ann, w, h, orientation):
    def point(x, y):
        return _point(x, y, w, h, orientation)

    extra = {k: v for k, v in ann.items() if k not in {"bbox", "segmentation"}}
    if "bbox" in ann:
        x, y, a, b = ann["bbox"]
        if a <= 0 or b <= 0:
            raise ValueError("Invalid box size")
        x1, y1 = point(x, y)
        x2, y2 = point(x + a, y + b)
        _annotation(
            item,
            label,
            "box",
            {"bbox": [min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)]},
            extra,
        )
    seg = ann.get("segmentation")
    if isinstance(seg, list):
        for polygon in seg:
            if len(polygon) < 6 or len(polygon) % 2:
                raise ValueError("Invalid polygon")
            mapped = [
                v for x, y in zip(polygon[::2], polygon[1::2]) for v in point(x, y)
            ]
            _annotation(item, label, "polygon", {"polygon": mapped}, extra)
    elif isinstance(seg, dict):
        _annotation(
            item,
            label,
            "mask",
            {"rle": seg, "mask": _overlay(_mask(seg, w, h), orientation)},
            extra,
        )
    elif seg is not None:
        raise ValueError("Invalid segmentation")
    if "bbox" not in ann and not seg:
        _annotation(item, label, "other", {}, extra)


class Joins:
    def __init__(self, names):
        self.names = set(names)
        self.lookup = {}
        self.annotations = defaultdict(list)
        self.info = {}
        self.labels = {}
        self.related = defaultdict(set)
        self.masks = {}
        self.csv = []
        self.orphans = []
        self.classes = {}
        for name in names:
            for key in (PurePosixPath(name).name, PurePosixPath(name).stem):
                self.lookup[key] = name if key not in self.lookup else None

    def match(self, key):
        if not key:
            return ""
        key = relative(key)
        if key in self.names:
            return key
        return self.lookup.get(key, "")

    def labels_csv(self, path, name):
        text = _bytes(path).decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if not reader.fieldnames or len(reader.fieldnames) > 256:
            raise ValueError("Missing or oversized labels header")
        rows = []
        for row in reader:
            if len(rows) >= 100000 or len(rows) * len(reader.fieldnames) > 1_000_000:
                raise ValueError("Labels exceed join limit")
            rows.append(row)
        keys = [
            key
            for key in reader.fieldnames
            if key.lower()
            in {"image", "path", "filename", "file_name", "file", "image_path"}
        ]

        def score(key):
            return sum(bool(self.match(row[key])) for row in rows)

        best = max(keys or reader.fieldnames, key=score)
        matched = ambiguous = orphan = 0
        seen = set()
        for i, row in enumerate(rows):
            linked = self.match(row[best])
            if not linked:
                ambiguous += int(linked is None)
                orphan += int(linked == "")
                if len(self.orphans) < 20:
                    self.orphans.append(
                        {
                            "path": name,
                            "row": i,
                            "reason": "ambiguous" if linked is None else "unmatched",
                        }
                    )
                continue
            seen.add(linked)
            matched += 1
            self.related[linked].add(name)
            self.labels[linked] = row
        self.csv.append(
            {
                "path": name,
                "key": best,
                "matched": matched,
                "total": len(rows),
                "match_rate": matched / len(rows) if rows else None,
                "ambiguous": ambiguous,
                "orphan_rows": orphan,
                "orphan_files": len(self.names - seen),
            }
        )

    def coco(self, path, name):
        data = json.loads(_bytes(path))
        if not isinstance(data, dict) or not isinstance(data.get("images"), list):
            return
        classes = {c["id"]: str(c["name"]) for c in data.get("categories", [])}
        self.classes.update(classes)
        by_id = {}
        for row in data["images"]:
            filename = relative(row["file_name"])
            key = self.match(filename)
            if key is None:
                self.orphans.append(
                    {"path": name, "id": row["id"], "reason": "ambiguous"}
                )
                continue
            key = key or filename
            by_id[row["id"]] = key
            self.info[key] = row
            self.related[key].add(name)
        for ann in data.get("annotations", []):
            key = by_id.get(ann["image_id"])
            if not key:
                self.orphans.append(
                    {"path": name, "id": ann.get("id"), "reason": "missing image id"}
                )
                continue
            label = classes.get(ann.get("category_id"))
            self.annotations[key].append((label, ann))

    def link_mask(self, name):
        parts = PurePosixPath(name).parts
        stem = PurePosixPath(
            *(p for p in parts if p.lower() not in ("mask", "masks"))
        ).with_suffix("")
        linked = self.lookup.get(stem.name)
        for suffix in IMAGE_SUFFIXES:
            candidate = str(stem) + suffix
            if candidate in self.names:
                linked = candidate
                break
        if linked:
            self.masks[linked] = name
            self.related[linked].add(name)
        else:
            self.orphans.append({"path": name, "reason": "unpaired mask"})


def _record(root, name, joins, preview, archive):
    path = PurePosixPath(name)
    split = next(
        (folder for folder in path.parts[:-1] if folder.lower() in _SPLITS), None
    )
    label = path.parent.name
    labels = (
        [label]
        if label and label != split and label.lower() not in {"images", "photos"}
        else []
    )
    item = sample(name, {"archive": root.name, "member": name} if archive else {})
    if name in joins.labels:
        row = joins.labels[name]
        item["values"] = row
        split = row.get("split") or split
        value = row.get("label") or row.get("class")
        if value:
            labels = [value]
    anns = joins.annotations.get(name, [])
    if name in joins.info:
        labels = sorted({c for c, _ in anns if c is not None})
    item.update(split=split, labels=labels, related=sorted(joins.related.get(name, [])))
    item["instances"] = dict(Counter(c for c, _ in anns if c is not None))
    if name not in joins.names:
        item["issues"].append("missing file")
        return item
    try:
        data = _member(archive, name) if archive else _bytes(source(root, name))
        item.update(hash=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        im = _open(data)
        w, h = im.size
        orientation = im.getexif().get(274, 1)
        if orientation not in range(1, 9):
            orientation = 1
        oriented = ImageOps.exif_transpose(im)
        item["stats"] = {
            "width": oriented.width,
            "height": oriented.height,
            "channels": len(im.getbands()),
            "orientation": orientation,
        }
        item.update(item["stats"])
        if preview:
            item["thumbnail"] = _uri(_encode(oriented))
    except (OSError, ValueError, Image.DecompressionBombError, zipfile.BadZipFile):
        item["issues"].append("unreadable image")
        return item
    info = joins.info.get(name, {})
    if info.get("width", w) != w or info.get("height", h) != h:
        item["issues"].append("invalid dimensions")
    for label, ann in anns:
        try:
            if label is None:
                raise ValueError("Unknown class")
            _coco(item, label, ann, w, h, orientation)
        except (ValueError, TypeError, OverflowError):
            item["issues"].append("invalid annotation")
    if name in joins.masks:
        mask_name = joins.masks[name]
        try:
            mask = _open(_bytes(source(root, mask_name)))
            if mask.size != (w, h) or mask.mode not in ("1", "L", "P", "I", "I;16"):
                raise ValueError("Invalid mask")
            a = np.asarray(mask)
            class_ids = np.unique(a)
            if len(class_ids) > 128:
                raise ValueError("Too many mask classes")
            for value in class_ids:
                if value == 0:
                    continue
                label = joins.classes.get(int(value), str(value))
                alpha = Image.fromarray((a == value).astype("uint8") * 135)
                _annotation(
                    item,
                    label,
                    "mask",
                    {
                        "path": mask_name,
                        "value": int(value),
                        "mask": _overlay(alpha, orientation),
                    },
                    {},
                )
                if label not in item["labels"]:
                    item["labels"].append(label)
        except (ValueError, OSError, Image.DecompressionBombError):
            item["issues"].append("invalid mask")
    return item


def records(root, paths, report, full, seed, limit):
    archive = None
    if root.is_file() and root.suffix.lower() == ".zip":
        if root.stat().st_size > 512 * 1024 * 1024:
            raise ValueError("ZIP exceeds local image scan limit")
        archive = zipfile.ZipFile(root)
        paths = [relative(p.filename) for p in archive.infolist() if not p.is_dir()]
        if len(paths) > 100000 or len(set(paths)) != len(paths):
            archive.close()
            raise ValueError("Duplicate paths or oversized ZIP directory")
    elif root.is_file():
        root = root.parent
    try:
        names = []
        masks = []
        for name in paths:
            p = PurePosixPath(name)
            if p.suffix.lower() in IMAGE_SUFFIXES:
                target = (
                    masks
                    if any(part.lower() in {"mask", "masks"} for part in p.parts[:-1])
                    else names
                )
                target.append(name)
        joins = Joins(names)
        if not archive:
            for name in paths:
                suffix = Path(name).suffix.lower()
                if suffix == ".csv":
                    joins.labels_csv(source(root, name), name)
                elif suffix == ".json":
                    joins.coco(source(root, name), name)
            for name in masks:
                joins.link_mask(name)
        names = sorted(joins.names | joins.info.keys())
        if not names:
            raise ValueError("No image files in this source")
        report["structure"].update(
            rows=len(names),
            format="zip"
            if archive
            else "coco"
            if joins.info
            else "imagefolder"
            if len(names) > 1
            else Path(names[0]).suffix[1:].lower(),
        )
        report["stats"].update(
            joins=joins.csv, orphans=joins.orphans[:20], orphan_count=len(joins.orphans)
        )
        if joins.classes:
            report["spec"].setdefault("declared", {})["classes"] = list(
                joins.classes.values()
            )
        if not full and len(names) > limit:
            names = sorted(random.Random(seed).sample(names, limit))
        for i, name in enumerate(names):
            with _RENDER:
                yield _record(root, name, joins, i < 32, archive)
    finally:
        if archive:
            archive.close()
