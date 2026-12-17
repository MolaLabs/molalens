"""Inspect selected dataset sources in place."""

import os
from collections import Counter, defaultdict
from pathlib import Path

from . import adapters, images, index, tables
from .schema import validate_report

_READERS = {}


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


def _check(name, count, coverage, groups=None, available=True):
    complete = coverage["complete"] and available
    status = "unknown"
    if count:
        status = "warning" if name in {"long text", "duplicate"} else "fail"
    elif complete:
        status = "pass"
    message = f"{count} affected" if count or complete else "Not fully checked"
    if groups is not None and (count or complete):
        message += f" in {groups} groups"
    return {
        "name": name,
        "status": status,
        "count": count if count or complete else None,
        "groups": groups if count or complete else None,
        "message": message,
        "coverage": coverage | {"complete": complete},
    }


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
    with index.build(output, report) as db:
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
        counts = Counter()
        splits = Counter()
        classes = defaultdict(Counter)
        instances = Counter()
        dimensions = Counter()
        hashed = count = 0
        args = {"adapter": adapter} if adapter else {}
        if streams:
            if producer is not tables.records:
                raise ValueError("This reader requires a local file")
            args["streams"] = streams
        for item in producer(path, paths, report, full, seed, limit, **args):
            if cancel and cancel():
                raise InterruptedError("Inspection cancelled")
            db.add(item)
            count += 1
            if progress and count % 256 == 0:
                progress(count, structure.get("rows"))
            hashed += int(bool(item.get("hash")))
            counts.update(set(item["issues"]))
            split = item.get("split")
            if split:
                splits[split] += 1
            for label in set(item["labels"]):
                classes[label][split or "unassigned"] += 1
            instances.update(item.get("instances", {}))
            if "width" in item:
                dimensions[item["width"], item["height"], item["channels"]] += 1
            if len(classes) > 100000 or len(splits) > 1024:
                raise ValueError("Too many classes or splits")
        if progress:
            progress(count, structure.get("rows"))
        total = structure.get("rows")
        complete = total == count
        method = (
            "all records"
            if complete
            else (
                "seeded files"
                if modality == "image"
                else "seeded row-group prefixes"
                if fmt in ("parquet", "pq")
                else "prefix"
            )
        )
        coverage = {
            "processed": count,
            "total": total,
            "complete": complete,
            "seed": seed,
            "method": method,
            "unit": "records",
        }
        report["coverage"]["sample"] = coverage
        if output is not None:
            report["coverage"]["index"] = coverage
        stats = report["stats"]
        if producer is tables.records:
            tables.count_bins(db.db, stats, cancel)
        stats["splits"] = dict(splits)
        stats["classes"] = []
        for label, by_split in sorted(classes.items()):
            row = {
                "name": label,
                "images": sum(by_split.values()),
                "instances": instances[label],
                "splits": dict(by_split),
            }
            db.add(row | {"id": label}, "classes")
            if len(stats["classes"]) < 256:
                stats["classes"].append(row)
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
        fields = structure.get("fields") or []
        spec.update(
            fields=fields,
            classes=sorted(classes)[:256],
            splits=sorted(splits),
            modalities=report["modalities"],
            source=report["source"]["name"],
        )
        spec.setdefault("label", None)
        spec.setdefault("licence", None)
        spec.setdefault("inferred", {}).update(label=spec["label"])
        spec["measured"] = {
            "fields": fields,
            "classes": spec["classes"],
            "splits": spec["splits"],
            "class_count": len(classes),
        }
        if len(classes) > 256:
            report["warnings"].append(
                "Showing 256 classes. Use the index for the full list."
            )
        spec["dimensions"] = [
            {"width": w, "height": h, "channels": c, "count": n}
            for (w, h, c), n in dimensions.most_common(100)
        ]
        expected = (
            {"missing file", "unreadable image", "invalid annotation"}
            if modality == "image"
            else {"empty value"}
        )
        if "text" in report["modalities"]:
            expected.add("long text")
            if any(f["role"] == "chat" for f in fields):
                expected.add("empty turn")
        if stats.get("orphan_count"):
            counts["orphan annotation"] = stats["orphan_count"]
        outcomes = [
            _check(name, counts[name], coverage)
            for name in sorted(expected | counts.keys())
        ]
        for name, (affected, groups) in db.duplicates().items():
            scope = coverage | {
                "processed": hashed,
                "complete": complete and hashed == count,
            }
            available = name != "split leakage" or len(splits) > 1
            outcomes.append(_check(name, affected, scope, groups, available))
        report["checks"] = outcomes
        report["capabilities"] += ["sample", "check"] + (["index"] if output else [])
    return validate_report(report)
