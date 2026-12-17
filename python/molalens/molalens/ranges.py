"""Inspect a bounded inventory over a caller-provided byte transport."""

import io
import tempfile
from copy import deepcopy
from functools import lru_cache
from functools import partial as bind
from pathlib import Path, PurePosixPath

from . import datasets, models
from ._tensors import RangeSource
from .api import inspect
from .privacy import portable
from .probe import identify


class _RangeLimit(datasets.ScanLimit):
    pass


class _Stream(io.RawIOBase):
    def __init__(self, size, read):
        self.size = size
        self.position = 0
        self._read = read

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        at = (0, self.position, self.size)[whence] + offset
        if not 0 <= at <= self.size:
            raise ValueError("Invalid source position")
        self.position = at
        return at

    def readinto(self, buffer):
        length = min(len(buffer), self.size - self.position)
        if length:
            buffer[:length] = self._read(self.position, length)
            self.position += length
        return length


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
    roles=None,
    max_rows=None,
    transfer_only=False,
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
                roles=roles,
                full=full,
                limit=limit,
            )
            if report["source"]["name"] == root.name:
                report["source"]["name"] = "folder"
        else:
            headers = {}

            def available(length, steps):
                return length <= budget and steps <= requests

            def bounded_read(index, start, length):
                nonlocal budget, requests
                if start < 0 or length < 0 or start + length > files[index].size:
                    raise ValueError("Invalid source range")
                if not length:
                    return b""
                if (index, start, length) in headers:
                    return headers[index, start, length]
                if not available(length, 1):
                    raise _RangeLimit("Insufficient range budget")
                budget -= length
                requests -= 1
                data = read(index, start, length)
                if len(data) != length:
                    raise ValueError("Short source read")
                return data

            def probe_read(index, start, length):
                data = bounded_read(index, start, length)
                headers[index, start, length] = data
                return data

            # Reuse the probe and Parquet footer while reading the body in bounded blocks.
            stream_full = (
                full
                and len(files) == 1
                and Path(names[0]).suffix.lower()
                in {".csv", ".tsv", ".jsonl", ".ndjson", ".parquet", ".pq"}
            )
            if stream_full:
                size = files[0].size
                if size > budget or chunks > requests:
                    raise _RangeLimit("Table exceeds the full scan read budget")

                def fetch(start):
                    return bounded_read(0, start, min(chunk_size, size - start))

                # PyArrow reopens the footer for each row group.
                body = lru_cache(maxsize=2)(fetch)
                tail = lru_cache(maxsize=2)(fetch)

                def window(start, length):
                    if start < 0 or length < 0 or start + length > size:
                        raise ValueError("Invalid table range")
                    end = start + length
                    pieces = []
                    while start < end:
                        base = start // chunk_size * chunk_size
                        block = tail if base + chunk_size > size - 65536 else body
                        pieces.append(block(base)[start - base : end - base])
                        start = base + chunk_size
                    return b"".join(pieces)

                report = identify(manifest, lambda _, at, n: window(at, n))
            else:
                report = identify(manifest, probe_read)
            fmt = report["structure"]["format"]
            if not partial and (
                fmt in ("safetensors", "gguf")
                or fmt == "transformers"
                and any(n.lower().endswith(".safetensors") for n in names)
            ):
                remote = {
                    name: RangeSource(size, bind(bounded_read, i), available)
                    for i, (name, size) in enumerate(manifest)
                }
                try:
                    report = models.inspect(
                        root,
                        deepcopy(report),
                        full=full,
                        output=output,
                        limit=limit,
                        remote=remote,
                    )
                except _RangeLimit:
                    report["warnings"].append(
                        "Metadata only. Model headers exceed the read budget."
                    )
            elif fmt in ("csv", "tsv", "parquet", "jsonl") and all(
                Path(n).suffix.lower()
                in {"." + fmt, {"parquet": ".pq", "jsonl": ".ndjson"}.get(fmt)}
                for n in names
            ):
                if stream_full:
                    stream = io.BufferedReader(_Stream(size, window), 256 * 1024)
                    stream.size = size
                    files = [stream]
                elif fmt == "jsonl":
                    streams = []
                    for i, file in enumerate(files):
                        stream = io.BufferedReader(
                            _Stream(file.size, bind(bounded_read, i)), 256 * 1024
                        )
                        stream.size = file.size
                        streams.append(stream)
                    files = streams
                else:
                    for stream in files:
                        stream.seek(0)
                report = datasets.inspect(
                    root,
                    report,
                    output=output,
                    full=full,
                    limit=limit,
                    streams=dict(zip(names, files)),
                    max_rows=max_rows,
                    transfer_only=transfer_only,
                    roles=roles,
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
