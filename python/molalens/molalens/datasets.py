"""Inspect selected dataset sources in place."""

import json
import os
from pathlib import Path

from moladata._data import DatasetSummary

from . import adapters, images, index, tables
from .schema import validate_report

_READERS = {}


class ScanLimit(ValueError):
    """The requested records do not fit the configured scan budget."""


def reader(*formats, modality):
    """Register a local record producer under its Lens format names."""

    def register(fn):
        for fmt in formats:
            _READERS[fmt] = (modality, fn)
        return fn

    return register


reader(
    "imagefolder",
    "coco",
    "zip",
    "jpeg",
    "jpg",
    "png",
    "bmp",
    "gif",
    "tiff",
    "tif",
    "webp",
    modality="image",
)(images.records)
reader(*(suffix[1:] for suffix in tables.SUFFIXES), modality="tabular")(tables.records)


def _paths(path, output):
    if path.is_file():
        yield path.name
        return
    for folder, dirs, files in os.walk(path):
        root = Path(folder)
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".")
            and not (root / d).is_symlink()
            and (root / d).resolve() != output
        )
        for name in sorted(files):
            file = root / name
            if name.startswith(".") or file.is_symlink() or not file.is_file():
                continue
            yield file.relative_to(path).as_posix()


def inspect(
    path,
    report,
    *,
    full=False,
    seed=42,
    limit=1000,
    output=None,
    adapter=None,
    max_characters=8192,
    cancel=None,
    progress=None,
    streams=None,
    column=None,
    roles=None,
    max_rows=None,
    transfer_only=False,
):
    """Inspect a bounded sample or scan all rows into a new revision."""
    if not 1 <= limit <= 1_000_000 or not 0 <= seed < 2**64 or max_characters < 1:
        raise ValueError("Invalid sample limit, seed or character threshold")
    path = Path(path).resolve(strict=True)
    output = Path(output).resolve() if output is not None else None
    if output == path:
        raise ValueError("Choose a separate output directory")
    structure = report["structure"]
    settings = report["settings"]
    settings.update(
        seed=seed,
        limit=limit,
        operation="check" if full else "sample",
        max_characters=max_characters,
    )
    spec = report["spec"]
    fmt = structure.get("format", "unknown").lower()
    if adapter is not None:
        adapter = adapters.load(adapter)
        spec["declared"] = getattr(adapter, "__lens_spec__", {})
        structure["format"] = fmt = "adapter"
        modality, producer = "tabular", tables.records
    elif fmt in _READERS:
        modality, producer = _READERS[fmt]
    else:
        raise ValueError(f"No dataset reader for {fmt}")
    report.update(kind="dataset", modalities=[modality])
    paths = []
    with index.build(output, report, compact=transfer_only) as db:
        for name in streams if streams else _paths(path, output):
            if len(paths) >= 100000:
                raise ValueError(
                    "Directory exceeds the local 100,000-file inventory limit"
                )
            paths.append(name)
            file = path / name if path.is_dir() else path
            db.add(
                {
                    "id": index.digest(name),
                    "path": name,
                    "size_bytes": streams[name].size
                    if streams
                    else file.stat().st_size,
                },
                "files",
            )
        if "lens_adapter.py" in paths and not adapter:
            report["warnings"].append(
                "Found lens_adapter.py. Select it explicitly to run trusted Python."
            )
        aggregate = DatasetSummary()
        count = 0
        args = {"adapter": adapter} if adapter else {}
        if roles:
            if producer is tables.records:
                args["roles"] = roles
            else:
                report["warnings"].append("Column assignments require a table.")
        if streams:
            if producer is not tables.records:
                raise ValueError("This reader requires a local file")
            args["streams"] = streams
        for item in producer(path, paths, report, full, seed, limit, **args):
            if cancel and cancel():
                raise InterruptedError("Inspection cancelled")
            if max_rows is not None and count >= max_rows:
                raise ScanLimit("Table exceeds the scan row budget")
            db.add(item)
            count += 1
            if progress and count % 256 == 0:
                progress(count, structure.get("rows"))
            size = None
            if "width" in item:
                size = (item["width"], item["height"], item["channels"])
            aggregate.add(
                item["labels"],
                item.get("split") or "",
                item["issues"],
                item.get("instances", {}),
                bool(item.get("hash")),
                size,
            )
        if progress:
            progress(count, structure.get("rows"))
        stats = report["stats"]
        fields = structure.get("fields") or []
        summary = json.loads(
            aggregate.result(
                json.dumps(
                    {
                        "total": structure.get("rows"),
                        "seed": seed,
                        "format": fmt,
                        "image": modality == "image",
                        "text": "text" in report["modalities"],
                        "chat": any(f["role"] == "chat" for f in fields),
                        "orphans": stats.get("orphan_count", 0),
                        "duplicates": db.duplicates(),
                    }
                )
            )
        )
        report["checks"] = summary["checks"]
        report["coverage"]["sample"] = summary["coverage"]
        if output is not None:
            report["coverage"]["index"] = summary["coverage"]
        if producer is tables.records:
            tables.count_bins(db.db, stats, cancel)
        stats["splits"] = summary["splits"]
        stats["classes"] = []
        while rows := json.loads(aggregate.take_classes()):
            if not stats["classes"]:
                stats["classes"] = rows
            for row in rows:
                db.add(row | {"id": row["name"]}, "classes")
        for col in stats.get("columns", []):
            db.add(col | {"id": col["name"]}, "columns")
        if column is not None:
            selected = [c for c in stats.get("columns", []) if c["name"] == column]
            if not selected:
                raise ValueError(f"No column named {column}")
            settings["column"] = column
            stats["columns"] = selected
        elif len(stats.get("columns", [])) > 256:
            stats["columns"] = stats["columns"][:256]
            report["warnings"].append(
                "Showing the first 256 columns. Use the index for the full list."
            )
        spec.update(
            fields=fields,
            classes=[row["name"] for row in stats["classes"]],
            splits=sorted(stats["splits"]),
            modalities=report["modalities"],
            source=report["source"]["name"],
        )
        spec.setdefault("label", None)
        spec.setdefault("licence", None)
        if not settings.get("roles"):
            spec.setdefault("inferred", {}).update(label=spec["label"])
        spec["measured"] = {
            "fields": fields,
            "classes": spec["classes"],
            "splits": spec["splits"],
            "class_count": summary["class_count"],
        }
        if summary["class_count"] > 256:
            report["warnings"].append(
                "Showing 256 classes. Use the index for the full list."
            )
        spec["dimensions"] = summary["dimensions"]
        report["capabilities"] += ["sample", "check"] + (["index"] if output else [])
    return validate_report(report)
