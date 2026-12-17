"""Inspect a bounded inventory over a caller-provided byte transport."""

import tempfile
from pathlib import Path, PurePosixPath

from . import datasets, models
from ._tensors import RangeSource
from .api import inspect
from .privacy import portable
from .probe import identify


def inspect_ranges(
    names,
    files,
    read,
    *,
    budget,
    requests=128,
    full=False,
    limit=1000,
    partial=False,
    output=None,
):
    """Use read(index, start, length) for metadata and selected original bytes."""
    if len(set(names)) != len(files) or len(names) != len(files):
        raise ValueError("Duplicate or incomplete file inventory")
    for name in names:
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != name
            or "\\" in name
        ):
            raise ValueError("Invalid source path")
    if partial:
        output = None
    manifest = [(n, f.size) for n, f in zip(names, files)]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        chunk_size = 4 * 1024**2
        chunks = sum((f.size + chunk_size - 1) // chunk_size for f in files)
        if chunks <= requests and sum(f.size for f in files) <= min(
            budget, 48 * 1024**2
        ):
            for i, (name, size) in enumerate(manifest):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    for offset in range(0, size, chunk_size):
                        chunk = read(i, offset, min(chunk_size, size - offset))
                        stream.write(chunk)
                    if stream.tell() != size:
                        raise ValueError("Short source read")
            report = inspect(
                root / names[0] if len(files) == 1 and "/" not in names[0] else root,
                output=output,
                full=full,
                limit=limit,
            )
            if report["source"]["name"] == root.name:
                report["source"]["name"] = "folder"
        else:

            def bounded_read(index, start, length):
                nonlocal budget, requests
                if length > budget or requests <= 0:
                    raise ValueError("Insufficient range budget")
                budget -= length
                requests -= 1
                return read(index, start, length)

            report = identify(manifest, bounded_read)
            fmt = report["structure"]["format"]
            if fmt == "safetensors" and len(files) == 1:
                source = RangeSource(
                    files[0].size,
                    lambda start, size: bounded_read(0, start, size),
                    budget,
                    requests,
                )
                report = models.inspect(
                    Path(names[0]),
                    report,
                    full=full,
                    output=output,
                    limit=limit,
                    remote=source,
                )
            elif fmt in ("csv", "tsv", "parquet") and all(
                Path(n).suffix.lower()
                in {"." + fmt, ".pq" if fmt == "parquet" else "." + fmt}
                for n in names
            ):
                report = datasets.inspect(
                    root,
                    report,
                    output=output,
                    full=full,
                    limit=limit,
                    streams=dict(zip(names, files)),
                )
            else:
                report["warnings"].append(
                    "Metadata only. Values exceed the read budget."
                )
        if report["spec"].get("source") == root.name:
            report["spec"]["source"] = report["source"]["name"]
        if partial:
            report["warnings"].append("Only selected files were inspected.")
            report["coverage"]["inventory"] = {
                "complete": False,
                "processed": len(files),
                "method": "spaced files",
            }
            for scope in report["coverage"].values():
                scope["complete"] = False
            for check in report["checks"]:
                if check["status"] == "pass":
                    check["status"] = "unknown"
            report["structure"].pop("rows", None)
        return portable(report)
