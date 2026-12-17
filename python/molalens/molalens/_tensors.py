"""Read numeric storage identified by the safe metadata probe."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from moladata._data import (
    TensorDistance,
    TensorRanges,
    TensorStats,
    tensor_cost,
    tensor_width,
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


def _legacy(path: Path, info: dict) -> dict:
    by_key = {layer["storage"]: layer for layer in info["layers"]}
    result = {}
    if info.get("metadata_complete"):
        offset = info["payload"]
        with path.open("rb") as file:
            for key in info["storage_order"]:
                if key not in by_key:
                    break
                layer = by_key[key]
                count = int.from_bytes(_read(file, offset, 8), "little")
                if count != layer["storage_elements"]:
                    break
                size = count * tensor_width(layer["dtype"])
                result[key] = {"offset": offset + 8, "length": size}
                offset += 8 + size
                if offset > path.stat().st_size:
                    raise ValueError("Truncated legacy storage")
    return result


def storages(path: Path, info: dict) -> dict:
    if info.get("legacy"):
        return _legacy(path, info)
    members = info.get("members", [])
    result = {}
    with path.open("rb") as file:
        for member in members:
            _, sep, key = member["path"].rpartition("/data/")
            order = member["path"].endswith("/byteorder")
            if not (sep or order):
                continue
            if "offset" not in member:
                h = _read(file, member["local_header"], 30)
                if (
                    h[:4] != b"PK\x03\x04"
                    or int.from_bytes(h[8:10], "little") != member["method"]
                ):
                    raise ValueError("Invalid local ZIP header")
                offset = (
                    member["local_header"]
                    + 30
                    + int.from_bytes(h[26:28], "little")
                    + int.from_bytes(h[28:30], "little")
                )
                member = member | {"offset": offset}
            if member["method"] == 0 and member["compressed"] != member["length"]:
                raise ValueError("Invalid storage size")
            if order:
                if (
                    member["method"]
                    or member["length"] != 6
                    or _read(file, member["offset"], 6) != b"little"
                ):
                    raise ValueError("Unsupported tensor byte order")
            elif key in result:
                raise ValueError("Ambiguous tensor storage")
            else:
                result[key] = member
    return result


@dataclass
class RangeSource:
    size: int
    read: Callable[[int, int], bytes]
    available: Callable[[int, int], bool]

    def fits(self, count: int, width: int, full: bool) -> bool:
        values, steps = tensor_cost(count, full)
        return self.available(width * values, steps)


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    count: int
    dtype: str
    width: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    span: int
    remote: RangeSource | None = None

    def chunks(self, full: bool, seed: int) -> Iterator[bytes]:
        with nullcontext(None) if self.remote else self.path.open("rb") as file:
            array = None
            if self.strides and self.count:
                data = _read(file, self.offset, self.span)
                array = np.ndarray(
                    self.shape,
                    dtype=f"V{self.width}",
                    buffer=data,
                    strides=self.strides,
                )
            for start, count in TensorRanges(self.count, full, seed):
                if array is not None:
                    data = array.flat[start : start + count].tobytes()
                else:
                    width = self.width
                    offset, length = self.offset + width * start, width * count
                    if self.remote is not None:
                        data = self.remote.read(offset, length)
                        if len(data) != length:
                            raise ValueError("Truncated tensor storage")
                    else:
                        data = _read(file, offset, length)
                yield data


def tensor(
    path: Path,
    layer: dict,
    storage: dict,
    *,
    allow_external: bool,
    remote: RangeSource | None = None,
) -> Tensor:
    shape = tuple(layer["shape"])
    if len(shape) > 32 or any(
        type(n) is not int or n < 0 or n > 2**53 - 1 for n in shape
    ):
        raise ValueError("Invalid tensor shape")
    count = math.prod(shape)
    width = tensor_width(layer["dtype"])
    size = count * width
    offset, length = layer.get("offset"), layer.get("length")
    external = layer.get("external")
    strides = ()
    span = size
    if remote and (external or "storage" in layer):
        raise ValueError("Remote ranges need embedded contiguous tensors")
    if external:
        if not allow_external:
            raise ValueError("Select the model folder to read external tensors")
        path = selected_file(path.parent, external.get("location", ""))
        offset, length = (
            int(external.get("offset", 0)),
            int(external.get("length", size)),
        )
    elif "storage" in layer:
        member = storage.get(layer["storage"])
        if member is None or member.get("method", 0) != 0:
            raise ValueError("Missing or compressed Torch storage")
        if member["length"] != layer["storage_elements"] * width:
            raise ValueError("Torch storage size mismatch")
        start = layer["storage_offset"] * width
        offset, length = member["offset"] + start, member["length"] - start
        stride = layer["stride"]
        if len(stride) != len(shape) or any(v < 0 or v > 2**53 - 1 for v in stride):
            raise ValueError("Invalid tensor stride")
        if any(s != math.prod(shape[i + 1 :]) for i, s in enumerate(stride)):
            strides = tuple(s * width for s in stride)
            span = (
                width + sum((n - 1) * s for n, s in zip(shape, strides)) if count else 0
            )
            if span > 16 << 20 or count > 16 << 20 or size > span:
                raise ValueError("Strided storage exceeds limit or repeats values")
    elif offset is None:
        raise ValueError("No readable weight range")
    if length is None:
        length = size
    file_size = remote.size if remote else path.stat().st_size
    if offset < 0 or length < span or offset + length > file_size:
        raise ValueError("Tensor range outside the selected file")
    if "storage" not in layer and length != size:
        raise ValueError("Tensor size does not match shape")
    return Tensor(
        path,
        offset,
        count,
        layer["dtype"],
        width,
        shape,
        strides,
        span,
        remote,
    )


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
        scan.add(t.dtype, data)
    return json.loads(scan.result(t.count))


def distance(left: Tensor, right: Tensor) -> dict:
    scan = TensorDistance()
    for a, b in zip(left.chunks(True, 0), right.chunks(True, 0), strict=True):
        scan.pair(left.dtype, a, right.dtype, b)
    return json.loads(scan.result(left.count))
