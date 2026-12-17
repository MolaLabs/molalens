"""Profile finite values, classes and character lengths in bounded batches."""

import base64
import itertools
import json
import math
import random
from pathlib import Path

import pyarrow as pa
from moladata._data import DatasetHistogram, dataset_distribution, dataset_role
from moladata.dataset import Field, frequencies
from moladata.sources import read
from pyarrow import csv, parquet

from . import images
from .index import digest, sample

SUFFIXES = {
    ".csv",
    ".tsv",
    ".parquet",
    ".pq",
    ".jsonl",
    ".ndjson",
    ".arrow",
    ".ipc",
    ".feather",
}
_BATCH = 512


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": str(value)}
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode()}
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    return str(value)


class Column:
    def __init__(self, name, dtype, seed, capacity, role):
        self.name = name
        self.role = role
        self.field = Field(dtype, capacity, seed)
        self.distinct = set()
        self.cap = capacity

    def add(self, array):
        self.field.add(array)
        if self.distinct is not None:
            for v in array.to_pylist():
                if v is not None:
                    self.distinct.add(digest(_safe(v)))
                    if len(self.distinct) > self.cap:
                        self.distinct = None
                        break

    def result(self):
        field = self.field
        finite, zeros, nan, inf, moments = field.acc.result()
        if field.kind in ("numeric", "text"):
            info = {
                "type": field.dtype,
                "kind": field.kind,
                "infinite": inf,
                "finite": finite,
                "units": "characters" if field.kind == "text" else "value",
            }
            if field.kind == "text":
                categories = field.categories
                info["top"] = frequencies(categories)[:10] if categories else []
                info["distinct"] = len(categories) if categories is not None else None
            if moments:
                mean, std, low, high, _ = moments
                if field.integer_bounds is not None:
                    low, high = field.integer_bounds
                    if low < -(2**53) or high > 2**53:
                        info["precision"] = "float64 estimates, exact integer bounds"
                info.update(mean=mean, std=std, min=low, max=high)
                info.update(
                    json.loads(dataset_distribution(field.acc.sample(), finite))
                )
        else:
            info = field.finish(20)
        info.update(
            name=self.name,
            role=self.role,
            distinct=len(self.distinct)
            if self.distinct is not None
            else info.get("distinct"),
        )
        info.update(missing=field.nulls, zeros=zeros, nan=nan, inf=inf)
        return info


def _json_rows(stream):
    while True:
        line = stream.readline(1024 * 1024 + 1)
        if not line:
            return
        if len(line) > 1024 * 1024:
            raise ValueError("JSONL row exceeds 1 MiB")
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected one JSON object per line")
            yield row


def _objects(rows):
    iterator = iter(rows)
    while True:
        part = list(itertools.islice(iterator, 64))
        if not part:
            break
        keys = list(dict.fromkeys(k for row in part for k in row))
        yield pa.record_batch(
            [pa.array([row.get(k) for row in part]) for k in keys], names=keys
        )


def _batches(path, fmt):
    if fmt in ("jsonl", "ndjson"):
        with path.open("rb") as stream:
            yield from _objects(_json_rows(stream))
    elif fmt in ("csv", "tsv"):
        options = csv.ParseOptions(
            delimiter="\t" if fmt == "tsv" else ",", newlines_in_values=True
        )
        with csv.open_csv(
            path,
            parse_options=options,
            convert_options=csv.ConvertOptions(
                strings_can_be_null=True, null_values=[""]
            ),
        ) as stream:
            for batch in stream:
                for start in range(0, len(batch), _BATCH):
                    yield batch.slice(start, _BATCH)
    else:
        for batch in read(path, None, _BATCH, None):
            if isinstance(batch, pa.RecordBatch):
                yield batch


def _groups(paths, seed, full, limit, structure):
    groups = []
    total = group_count = 0
    schema = None
    shards = []
    remaining = 128 * 1024
    unified = {}
    for name, p in paths:
        with parquet.ParquetFile(p) as f:
            group_count += f.num_row_groups
            if group_count > 200000:
                raise ValueError("Too many Parquet row groups")
            fields = f.schema_arrow
            field_names = set(fields.names)
            if len(field_names) != len(fields):
                raise ValueError("Duplicate Parquet columns")
            if schema is None:
                schema = fields
            for field in fields:
                if field.name not in unified or pa.types.is_null(unified[field.name]):
                    unified[field.name] = field.type
            if len(unified) > 4096:
                raise ValueError("Too many Parquet columns")
            if len(shards) < 128 and remaining > 0:
                first_names = set(schema.names)
                differences = []
                for field in fields:
                    if field.name not in first_names:
                        differences.append(f"Added {field.name}")
                    elif field.type != schema.field(field.name).type:
                        differences.append(f"{field.name} changed to {field.type}")
                differences.extend(
                    f"Missing {key}" for key in schema.names if key not in field_names
                )
                shard = {
                    "path": name,
                    "rows": f.metadata.num_rows,
                    "row_groups": f.num_row_groups,
                    "fields": [
                        {"name": field.name, "type": str(field.type)}
                        for field in fields
                    ],
                    "schema_difference": ", ".join(differences)[:512],
                }
                remaining -= len(json.dumps(shard))
                if remaining >= 0:
                    shards.append(shard)
            offset = 0
            for i in range(f.num_row_groups):
                n = f.metadata.row_group(i).num_rows
                if n:
                    groups.append((name, p, i, offset, n))
                offset += n
            total += f.metadata.num_rows
    structure.update(
        rows=total, row_groups=group_count, shards=shards, shard_count=len(paths)
    )
    if not full and total > limit:
        random.Random(seed).shuffle(groups)
    left = total if full else min(total, limit)
    for position, (name, p, group, start, n) in enumerate(groups):
        if not left:
            break
        with parquet.ParquetFile(p) as f:
            take = (
                min(left, n)
                if full or total <= limit
                else min(n, max(1, math.ceil(left / min(len(groups) - position, 32))))
            )
            taken = 0
            for batch in f.iter_batches(
                batch_size=min(take, _BATCH), row_groups=[group], use_threads=False
            ):
                batch = batch.slice(0, take - taken)
                if batch.schema.names != list(unified):
                    names = set(batch.schema.names)
                    batch = pa.record_batch(
                        [
                            batch.column(k) if k in names else pa.nulls(len(batch))
                            for k in unified
                        ],
                        names=list(unified),
                    )
                yield name, start + taken, batch, group
                taken += len(batch)
                left -= len(batch)
                if taken >= take:
                    break


def _scan(paths, fmt, seed, full, limit, structure, adapter):
    if fmt in ("parquet", "pq") and not adapter:
        yield from _groups(paths, seed, full, limit, structure)
        return
    if len(paths) > 1:
        structure.pop("rows", None)
        if not full:
            random.Random(seed).shuffle(paths)
    left = limit
    for name, p in paths:
        offset = 0
        batches = _objects(adapter(p)) if adapter else _batches(p, fmt)
        for batch in batches:
            if not full and not left:
                return
            take = len(batch) if full else min(left, len(batch))
            yield name, offset, batch.slice(0, take), None
            if take < len(batch):
                return
            offset += take
            left -= take
    structure["exhausted"] = True


def _turns(values, key, issues):
    conversation = values.get(key)
    turns = []
    if not isinstance(conversation, list):
        issues.append("invalid conversation")
        return turns
    for part in conversation:
        if not isinstance(part, dict):
            issues.append("invalid turn")
            continue
        role = part.get("role", part.get("from"))
        content = part.get("content", part.get("value"))
        if not isinstance(role, str) or not isinstance(content, str):
            issues.append("invalid turn")
            continue
        turns.append({"role": role, "content": content})
        if not content.strip():
            issues.append("empty turn")
    if not turns:
        issues.append("empty conversation")
    return turns


def _assign(names, report, requested):
    spec = report["spec"]
    inferred = {}
    for name in names:
        role = dataset_role(name)
        if role != "feature":
            inferred.setdefault(role, name)

    keys = ("label", "split", "id")
    applied = {}
    if requested:
        if not isinstance(requested, dict) or set(requested) - set(keys):
            report["warnings"].append(
                "Unsupported column role. Use label, split or id."
            )
        if isinstance(requested, dict):
            for role in keys:
                if role not in requested:
                    continue
                name = requested[role]
                if not isinstance(name, str) or not name or name not in names:
                    report["warnings"].append(
                        f"Unknown column for {role}. Ignoring this assignment."
                    )
                else:
                    applied[role] = name
            repeated = {
                v for v in applied.values() if list(applied.values()).count(v) > 1
            }
            if repeated:
                report["warnings"].append(
                    "A column cannot have multiple roles. Ignoring conflicting assignments."
                )
                applied = {k: v for k, v in applied.items() if v not in repeated}

    assigned = dict(applied)
    declared = spec.get("declared", {})
    for source in (declared, inferred):
        for role in (*keys, "text", "chat"):
            name = source.get(role)
            if role not in assigned and name in names and name not in assigned.values():
                assigned[role] = name
    if applied:
        report["settings"]["roles"] = applied
        spec.update({role: assigned.get(role) for role in keys})
        spec.setdefault("inferred", {}).update(
            {role: inferred.get(role) for role in keys}
        )
    return assigned


def records(
    root, paths, report, full, seed, limit, adapter=None, streams=None, roles=None
):
    structure = report["structure"]
    fmt = structure["format"].lower()
    files = (
        list(streams.items())
        if streams
        else (
            [
                (name, images.source(root, name))
                for name in paths
                if Path(name).suffix.lower() in SUFFIXES
            ]
            if root.is_dir()
            else [(root.name, root)]
        )
    )
    if adapter:
        files = [(root.name, root)]
        structure.pop("rows", None)
    if not files:
        raise ValueError("No readable tables")
    columns = {}
    conflicts = set()
    lengths = Column("length", pa.int64(), seed, 8192, "length")
    requested, roles = roles, {}
    count = 0
    for name, start, batch, group in _scan(
        files, fmt, seed, full, limit, structure, adapter
    ):
        names = batch.schema.names
        if len(set(names)) != len(names) or len(names) > 4096:
            raise ValueError("Duplicate or too many fields")
        if columns and list(columns) != names:
            raise ValueError("Schema changed between batches or shards")
        if not columns:
            capacity = max(128, min(16384, 500000 // max(1, len(names))))
            roles = _assign(names, report, requested)
            by_name = {value: key for key, value in roles.items()}
            for field in batch.schema:
                role = by_name.get(field.name, "feature")
                columns[field.name] = Column(
                    field.name, field.type, seed, capacity, role
                )
            if "chat" in roles or "text" in roles:
                report["modalities"] = ["text"]
        for key, col in columns.items():
            if key not in conflicts:
                try:
                    col.add(batch.column(key))
                except ValueError as exc:
                    if group is None or "Type changed" not in str(exc):
                        raise
                    conflicts.add(key)
        sizes = []
        for i, row in enumerate(batch.to_pylist()):
            row = _safe(row)
            path = name
            if adapter and "path" in row:
                path = images.relative(row["path"])
            item = sample(
                path,
                {
                    "row": start + i,
                    **({"row_group": group} if group is not None else {}),
                },
            )
            item["values"] = row
            item["hash"] = digest(
                {k: v for k, v in row.items() if k != roles.get("split")}
            )
            if "split" in roles and row[roles["split"]] is not None:
                item["split"] = str(row[roles["split"]])
            if "label" in roles and row[roles["label"]] is not None:
                item["labels"] = [str(row[roles["label"]])]
            issues = item["issues"]
            missing = [k for k, v in row.items() if v is None or v == ""]
            if missing:
                issues.append("empty value")
                item["stats"]["missing"] = missing
            if "chat" in roles:
                item["turns"] = _turns(row, roles["chat"], issues)
                size = sum(len(t["content"]) for t in item["turns"])
            elif "text" in roles:
                text = row[roles["text"]]
                if not isinstance(text, str):
                    issues.append("invalid text")
                    text = ""
                item["text"] = text
                size = len(text)
            else:
                size = None
            if size is not None:
                sizes.append(size)
                item["length"] = item["stats"]["length"] = size
                if size > report["settings"].get("max_characters", 8192):
                    issues.append("long text")
            count += 1
            yield item
        if sizes:
            lengths.add(pa.array(sizes, type=pa.int64()))
    if requested and not columns:
        report["warnings"].append("No columns available to apply the requested roles.")
    if structure.pop("exhausted", False):
        structure["rows"] = count
    if conflicts:
        report["warnings"].append(
            "Incompatible Parquet types. Column statistics omitted for mixed fields."
        )
    stats = [
        {"name": col.name, "role": col.role, "type": "mixed", "kind": "mixed"}
        if col.name in conflicts
        else col.result()
        for col in columns.values()
    ]
    report["stats"]["columns"] = stats
    structure["fields"] = [
        {k: col[k] for k in ("name", "role", "type")} for col in stats
    ]
    report["spec"]["label"] = roles.get("label")
    if "chat" in roles or "text" in roles:
        report["stats"]["length"] = lengths.result() | {
            "unit": "characters",
            "method": "Unicode code points in content only",
        }


def count_bins(db, stats, cancel=None):
    """Count indexed values exactly when quantiles use a bounded reservoir."""
    columns = {}
    for field in stats.get("columns", []) + (
        [stats["length"]] if "length" in stats else []
    ):
        if field.get("quantile_sample", 0) >= field.get("finite", 0) or not field.get(
            "histogram"
        ):
            continue
        low, high = float(field["min"]), float(field["max"])
        columns[None if field is stats.get("length") else field["name"]] = (
            field,
            DatasetHistogram(low, high),
        )
    if not columns:
        return
    for i, (body,) in enumerate(
        db.execute("SELECT body FROM records WHERE collection='examples'")
    ):
        if i % 256 == 0 and cancel and cancel():
            raise InterruptedError("Inspection cancelled")
        record = json.loads(body)
        for key, (_, histogram) in columns.items():
            value = record.get("length") if key is None else record["values"].get(key)
            if isinstance(value, str):
                value = len(value)
            if type(value) in (int, float):
                histogram.add(value)
    for field, histogram in columns.values():
        field["histogram_method"] = "indexed records"
        field["histogram"] = json.loads(histogram.result())
