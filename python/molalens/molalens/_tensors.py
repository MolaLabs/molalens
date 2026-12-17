"""Read numeric storage identified by the safe metadata probe."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from moladata._data import Column
from molamodel._core import Scan

_CHUNK = 65536
_SAMPLE = 16384
_BLOCKS = 16
_DTYPES = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "BF16": "<u2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U64": "<u8",
    "U32": "<u4",
    "U16": "<u2",
    "U8": "u1",
    "BOOL": "?",
}
_ALIASES = {np.dtype(v).name: k for k, v in _DTYPES.items() if k != "BF16"} | {
    "bfloat16": "BF16"
}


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


def _dtype(name: str) -> np.dtype:
    code = _DTYPES.get(_ALIASES.get(name, name))
    if not code:
        raise ValueError("Unsupported numeric encoding")
    return np.dtype(code)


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
                size = count * _dtype(layer["dtype"]).itemsize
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
    budget: int
    requests: int

    def reserve(self, count: int, width: int, full: bool) -> bool:
        # Never charge reads for a partial layer that cannot yield statistics.
        steps = (count + _CHUNK - 1) // _CHUNK if full or count <= _SAMPLE else _BLOCKS
        length = width * (count if full else min(count, _SAMPLE))
        if length > self.budget or steps > self.requests:
            return False
        self.budget -= length
        self.requests -= steps
        return True


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    count: int
    dtype: np.dtype
    bfloat: bool
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    span: int
    remote: RangeSource | None = None

    def chunks(self, ranges: Iterator[tuple[int, int]]) -> Iterator[np.ndarray]:
        with nullcontext(None) if self.remote else self.path.open("rb") as file:
            array = None
            if self.strides and self.count:
                data = _read(file, self.offset, self.span)
                array = np.ndarray(
                    self.shape, dtype=self.dtype, buffer=data, strides=self.strides
                )
            for start, count in ranges:
                if array is not None:
                    values = array.flat[start : start + count]
                else:
                    width = self.dtype.itemsize
                    offset, length = self.offset + width * start, width * count
                    if self.remote is not None:
                        data = self.remote.read(offset, length)
                        if len(data) != length:
                            raise ValueError("Truncated tensor storage")
                    else:
                        data = _read(file, offset, length)
                    values = np.frombuffer(data, dtype=self.dtype)
                if self.bfloat:
                    values = (values.astype("<u4") << 16).view("<f4")
                yield np.ascontiguousarray(values, dtype=np.float64)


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
    dtype = _dtype(layer["dtype"])
    width = dtype.itemsize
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
        dtype,
        layer["dtype"] in ("BF16", "bfloat16"),
        shape,
        strides,
        span,
        remote,
    )


def _ranges(n: int, full: bool, seed: int) -> Iterator[tuple[int, int]]:
    if full or n <= _SAMPLE:
        for i in range(0, n, _CHUNK):
            yield i, min(_CHUNK, n - i)
    else:
        rng = random.Random(seed)
        size = _SAMPLE // _BLOCKS
        for i in range(_BLOCKS):
            yield rng.randint(n * i // _BLOCKS, n * (i + 1) // _BLOCKS - size), size


def coverage(method, processed, total):
    return {
        "method": method,
        "processed": processed,
        "total": total,
        "complete": processed == total,
    }


def _finite(value):
    return value if math.isfinite(value) else None


def measure(t: Tensor, full: bool, seed: int) -> dict:
    scan = Column(_SAMPLE, seed)
    for values in t.chunks(_ranges(t.count, full, seed)):
        scan.add64(values)
    finite, zeros, nan, inf, moments = scan.result()
    processed = finite + nan + inf
    method = "all values" if processed == t.count else "seeded blocks across tensor"
    stats = {
        "finite": finite,
        "zeros": zeros,
        "nan": nan,
        "inf": inf,
        "coverage": coverage(method, processed, t.count),
    }
    if moments:
        stats.update(zip(("mean", "std", "min", "max", "l2"), map(_finite, moments)))
        sample = scan.sample()
        with np.errstate(over="ignore", invalid="ignore"):
            quantiles = np.quantile(sample, [0.01, 0.5, 0.99])
        stats.update(zip(("p1", "p50", "p99"), map(_finite, quantiles.tolist())))
        stats["distribution"] = coverage(
            "finite reservoir" if len(sample) < finite else "finite values",
            len(sample),
            finite,
        )
        if sample.min() == sample.max():
            counts, edges = [len(sample)], [float(sample[0])] * 2
        else:
            edges = [float(sample.min()), float(sample.max())]
            edges = [edges[0] * (1 - i / 32) + edges[1] * (i / 32) for i in range(33)]
            counts = np.histogram(sample, bins=edges)[0].tolist()
        stats["histogram"] = {"counts": counts, "edges": edges}
    return stats


def distance(left: Tensor, right: Tensor) -> dict:
    scan = Scan()
    a = left.chunks(_ranges(left.count, True, 0))
    b = right.chunks(_ranges(right.count, True, 0))
    for x, y in zip(a, b, strict=True):
        scan.add64(x)
        scan.pair(x, y)
    pairs, _, delta, _ = scan.difference()
    result = {
        "coverage": coverage("aligned finite pairs", pairs, left.count),
        "relative_l2": None,
    }
    if pairs != left.count:
        return result | {"status": "partial", "reason": "Nonfinite pairs"}
    if not pairs:
        return result | {"status": "same", "relative_l2": 0.0}
    norm = scan.result()[-1][-1]
    if not math.isfinite(norm) or not math.isfinite(delta):
        return result | {"status": "unknown", "reason": "Norm overflow"}
    if not norm and delta:
        return result | {"status": "changed", "reason": "Zero reference norm"}
    return result | {
        "status": "changed" if delta else "same",
        "relative_l2": _finite(delta / norm) if norm else 0.0,
    }
