"""Read numeric storage identified by the safe metadata probe."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from moladata._data import (
    TensorDistance,
    TensorLayout,
    TensorRanges,
    TensorStats,
    tensor_plan,
)


def selected_file(root: Path, name: str) -> Path:
    if not name or "\\" in name or ":" in name or "\0" in name:
        raise ValueError("Invalid model file reference")
    path = root
    for part in name.split("/"):
        if part in ("", ".", ".."):
            raise ValueError("File reference leaves the selected model")
        path = path / part
        if path.is_symlink():
            raise ValueError("Symbolic links are not model files")
    if not path.is_file():
        raise ValueError("Referenced model file is missing")
    return path


def _read(file, offset: int, length: int) -> bytes:
    if offset < 0 or length < 0 or length > 16 << 20:
        raise ValueError("Invalid or oversized tensor range")
    file.seek(offset)
    data = file.read(length)
    if len(data) != length:
        raise ValueError("Truncated tensor storage")
    return data


@dataclass
class RangeSource:
    size: int
    read: Callable[[int, int], bytes]
    available: Callable[[int, int], bool]


@dataclass(frozen=True)
class Tensor:
    path: Path
    layout: TensorLayout
    remote: RangeSource | None = None

    def chunks(self, full: bool, seed: int) -> Iterator[bytes]:
        with nullcontext(None) if self.remote else self.path.open("rb") as file:
            layout = self.layout
            storage = None
            if layout.strided:
                storage = _read(file, layout.offset, layout.span)
            for start, count in TensorRanges(layout.count, full, seed):
                if storage is not None:
                    yield layout.gather(storage, start, count)
                else:
                    offset, length = layout.range(start, count)
                    if self.remote is not None:
                        data = self.remote.read(offset, length)
                        if len(data) != length:
                            raise ValueError("Truncated tensor storage")
                        yield data
                    else:
                        yield _read(file, offset, length)


def resolve(path, name, size, info, folder, remote):
    """Resolve storage metadata, then bind local external files inside the selected folder."""
    metadata = json.dumps(info, ensure_ascii=False, separators=(",", ":"))
    with nullcontext(None) if remote else path.open("rb") as file:

        def read(start, length):
            return remote.read(start, length) if remote else _read(file, start, length)

        rows, layouts = tensor_plan(
            name, size, metadata, folder and remote is None, read
        )
    layers = json.loads(rows)
    tensors = {}
    for layer in layers:
        layout = layouts.get(layer["name"])
        if layout is None:
            continue
        target = path
        if layout.external:
            try:
                target = selected_file(path.parent, layout.external)
                if layout.offset + layout.span > target.stat().st_size:
                    raise ValueError("Tensor range outside the selected file")
            except (ValueError, OSError) as exc:
                layer["reason"] = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    else "Cannot read tensor storage"
                )
                continue
            layer["external"] = layout.external
        tensors[layer["name"]] = Tensor(target, layout, remote)
    return layers, tensors


def coverage(method, processed, total):
    return {
        "method": method,
        "processed": processed,
        "total": total,
        "complete": processed == total,
    }


def measure(t: Tensor, full: bool, seed: int) -> dict:
    scan = TensorStats(seed)
    for data in t.chunks(full, seed):
        scan.add(t.layout.dtype, data)
    return json.loads(scan.result(t.layout.count))


def distance(left: Tensor, right: Tensor) -> dict:
    scan = TensorDistance()
    for a, b in zip(left.chunks(True, 0), right.chunks(True, 0), strict=True):
        scan.pair(left.layout.dtype, a, right.layout.dtype, b)
    return json.loads(scan.result(left.layout.count))
