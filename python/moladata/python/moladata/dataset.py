"""Streaming tabular and text profiling."""

from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import types as t

from ._data import Column
from .report import Profile
from .sources import media_source, read


def kind(dtype):
    if t.is_dictionary(dtype):
        return kind(dtype.value_type)
    if t.is_null(dtype):
        return "null"
    if t.is_boolean(dtype):
        return "boolean"
    if t.is_string(dtype) or t.is_large_string(dtype):
        return "text"
    if t.is_integer(dtype) or t.is_floating(dtype) or t.is_decimal(dtype):
        return "numeric"
    if t.is_timestamp(dtype) or t.is_date(dtype):
        return "time"
    return "other"


def categories(counter, arr, cap, *, strict=False):
    if counter is None:
        return None
    counts = pc.value_counts(arr)
    if len(counts) <= cap + 1:
        for key, n in zip(counts.field(0).to_pylist(), counts.field(1).to_pylist()):
            if key is None:
                continue
            if isinstance(key, str) and len(key) > 256:
                break
            counter[key] += n
            if len(counter) > cap:
                break
        else:
            return counter
    if strict:
        raise ValueError(f"Too many labels or splits (limit {cap}), or a label exceeds 256 characters")
    return None


def frequencies(counts):
    return [
        {"value": key, "count": n}
        for key, n in sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))
    ]


class Field:
    def __init__(self, dtype, sample, seed):
        self.kind = kind(dtype)
        self.dtype = str(dtype)
        self.acc = Column(sample, seed)
        self.nulls = 0
        self.categories = Counter()
        self.start = self.end = None
        self.integer_bounds = None

    def add(self, arr):
        arr = decode(arr)
        self.nulls += arr.null_count
        if t.is_null(arr.type):
            return
        if self.kind == "null":
            self.kind = kind(arr.type)
            self.dtype = str(arr.type)
        if self.kind != kind(arr.type):
            raise ValueError(f"Type changed from {self.dtype} to {arr.type} between batches")
        if t.is_integer(arr.type) and arr.type.bit_width == 64 and arr.null_count < len(arr):
            lo, hi = pc.min_max(arr).as_py().values()
            if self.integer_bounds is not None:
                lo, hi = min(lo, self.integer_bounds[0]), max(hi, self.integer_bounds[1])
            self.integer_bounds = (lo, hi)
        if self.kind == "time":
            low, high = pc.min_max(arr).as_py().values()
            if low is not None:
                self.start = min(self.start, low) if self.start is not None else low
                self.end = max(self.end, high) if self.end is not None else high
            return
        if self.kind in ("boolean", "text"):
            self.categories = categories(self.categories, arr, 256)
        if self.kind not in ("numeric", "text"):
            return
        if self.kind == "text":
            arr = pc.utf8_length(arr)
        if arr.null_count:
            arr = pc.drop_null(arr)
        if t.is_decimal(arr.type) or t.is_float16(arr.type):
            arr = pc.cast(arr, pa.float64())
        values = arr.to_numpy(zero_copy_only=False)
        if values.dtype == np.float32:
            self.acc.add32(np.ascontiguousarray(values))
        else:
            self.acc.add64(np.ascontiguousarray(values, dtype=np.float64))

    def finish(self, bins):
        out = {"type": self.dtype, "kind": self.kind, "missing": self.nulls, "infinite": 0}
        if self.kind in ("text", "boolean"):
            if self.categories is not None:
                out.update(distinct=len(self.categories), top=frequencies(self.categories)[:10])
            else:
                out.update(distinct=None, top=[])
        if self.kind == "time" and self.start is not None:
            out.update(min=str(self.start), max=str(self.end))
        if self.kind not in ("numeric", "text"):
            return out
        n, zeros, nan, inf, stats = self.acc.result()
        out.update(
            finite=n,
            zeros=zeros,
            missing=self.nulls + nan,
            infinite=inf,
            units="characters" if self.kind == "text" else "value",
        )
        if stats is None:
            return out
        mean, std, low, high, _ = stats
        sample = self.acc.sample()
        q = np.quantile(sample, [0.05, 0.25, 0.5, 0.75, 0.95])
        if self.integer_bounds is not None:
            low, high = self.integer_bounds
            if low < -(2**53) or high > 2**53:
                out["precision"] = "float64 estimates, exact integer bounds"
        left, right = sample.min(), sample.max()
        if left == right:
            counts, edges = np.array([len(sample)]), np.array([left, right])
        else:
            edges = np.unique(np.linspace(left, right, bins + 1))
            counts, edges = np.histogram(sample, bins=edges)
        out.update(
            mean=mean,
            std=std,
            min=low,
            max=high,
            p05=q[0],
            p25=q[1],
            median=q[2],
            p75=q[3],
            p95=q[4],
            distribution={
                "method": "sample" if n > len(sample) else "full",
                "observations": len(sample),
                "counts": counts.tolist(),
                "edges": edges.tolist(),
            },
        )
        return out


class Labels:
    def __init__(self):
        self.rows = 0
        self.counts = Counter()
        self.invalid = 0

    def add(self, arr):
        self.rows += len(arr)
        if t.is_null(arr.type):
            return
        if kind(arr.type) not in ("boolean", "text", "numeric") or t.is_decimal(arr.type):
            raise TypeError("Labels must be strings, booleans, integers or floats")
        if t.is_floating(arr.type):
            self.invalid += pc.sum(pc.is_inf(arr)).as_py() or 0
            arr = pc.filter(arr, pc.is_finite(arr))
        categories(self.counts, arr, 1024, strict=True)

    def finish(self, positive):
        labeled = sum(self.counts.values())
        data = {
            "rows": self.rows,
            "labeled": labeled,
            "missing": self.rows - labeled - self.invalid,
            "invalid": self.invalid,
            "counts": frequencies(self.counts),
        }
        if positive is not None:
            n = self.counts[positive]
            data.update(positive=positive, positives=n, rate=n / labeled if labeled else None)
        return data


def decode(arr):
    if pa.types.is_dictionary(arr.type):
        return pc.dictionary_decode(arr)
    return arr


class Dataset:
    """Profile a local table. Example: Dataset('events.parquet').profile(target='fraud')."""

    def __init__(self, source, *, name=None):
        self.source = source
        self.name = name or (Path(source).name if isinstance(source, (str, Path)) else "Dataset")

    def profile(
        self,
        *,
        target=None,
        positive=None,
        split=None,
        columns=None,
        batch_size=65536,
        sample_size=8192,
        bins=24,
        seed=42,
        csv_types=None,
        image=None,
        mask=None,
        caption=None,
        prompt=None,
        answer=None,
        messages=None,
        id=None,
        classes=None,
        background=None,
        previews=0,
        root=None,
        max_pixels=40_000_000,
    ):
        """Scan rows once. Example: dataset.profile(target='label', positive=1, split='split')."""
        if (
            media_source(self.source)
            or any((image, mask, caption, prompt, answer, messages, previews, id, classes, root))
            or background is not None
        ):
            if target is not None or split is not None or positive is not None or columns is not None:
                raise ValueError("Run table and image profiles separately")
            try:
                from .vision import profile
            except ModuleNotFoundError as e:
                if e.name == "PIL":
                    raise ImportError("Install moladata[vision] for image profiling") from e
                raise
            return profile(
                self,
                image=image or "image",
                mask=mask,
                caption=caption,
                prompt=prompt,
                answer=answer,
                messages=messages,
                id=id,
                classes=classes,
                background=background,
                previews=previews,
                root=root,
                max_pixels=max_pixels,
                sample_size=sample_size,
                seed=seed,
                batch_size=batch_size,
                csv_types=csv_types,
            )
        if min(batch_size, sample_size, bins) < 1 or bins > 512:
            raise ValueError("Choose positive sizes and at most 512 bins")
        if target is None and (positive is not None or split is not None):
            raise ValueError("Set target to measure labels")
        if isinstance(positive, np.generic):
            positive = positive.item()
        if positive is not None and (
            not isinstance(positive, (str, int, float, bool))
            or (isinstance(positive, float) and not np.isfinite(positive))
        ):
            raise ValueError("Choose a finite, scalar positive label")
        if columns is not None:
            columns = [columns] if isinstance(columns, str) else list(columns)
            columns = list(dict.fromkeys(columns + [k for k in (target, split) if k is not None]))
            if not columns:
                raise ValueError("Choose at least one column")
        fields = None
        rows = 0
        labels = Labels()
        splits = {}
        for batch in read(self.source, columns, batch_size, csv_types):
            names = batch.schema.names
            if fields is None:
                for key in (target, split):
                    if key is not None and key not in names:
                        raise ValueError(f"Unknown column {key!r}")
                fields = {field.name: Field(field.type, sample_size, seed) for field in batch.schema}
            if list(fields) != names:
                raise ValueError("Columns changed between batches")
            if not len(batch):
                continue
            rows += len(batch)
            arrays = {
                key: decode(arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr)
                for key, arr in zip(names, batch.columns)
            }
            for key, arr in arrays.items():
                fields[key].add(arr)
            if target is not None:
                y = arrays[target]
                labels.add(y)
                if split is not None:
                    groups = arrays[split]
                    if not (t.is_integer(groups.type) or kind(groups.type) in ("text", "boolean", "null")):
                        raise TypeError("Use a string, integer or boolean split column")
                    keys = pc.unique(groups)
                    if len(keys) > 128:
                        raise ValueError("Too many splits (limit 128)")
                    for key in keys.to_pylist():
                        if isinstance(key, str) and len(key) > 256:
                            raise ValueError("Split names must be at most 256 characters")
                        mask = pc.is_null(groups) if key is None else pc.equal(groups, key)
                        splits.setdefault(key, Labels()).add(pc.filter(y, mask))
                        if len(splits) > 128:
                            raise ValueError("Too many splits (limit 128)")
        if not fields:
            raise ValueError("Provide a table with a schema")
        if positive is not None and labels.counts:
            types = {type(v) for v in labels.counts}
            if type(positive) not in types and not (
                types <= {float, int} and type(positive) in (float, int)
            ):
                raise ValueError("Use a positive value of the same type as the target")
        values = {name: field.finish(bins) for name, field in fields.items()}
        info = {
            "schema": 1,
            "producer": "moladata/0.1.0",
            "name": self.name,
            "rows": rows,
            "columns": values,
            "target": target,
            "split": split,
            "seed": seed,
            "sample_size": sample_size,
            "labels": labels.finish(positive) if target is not None else None,
            "splits": [{"name": k, **v.finish(positive)} for k, v in splits.items()],
        }
        return Profile(info)

    def summary(self, **options):
        """Alias for profile. Example: Dataset(table).summary().show()."""
        return self.profile(**options)
