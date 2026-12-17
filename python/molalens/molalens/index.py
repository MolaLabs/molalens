"""Write partitioned sample data and read one window of an immutable revision."""

import json
import re
import sqlite3
import tempfile
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .privacy import portable
from .query import TABLES, Records, digest, encode, export_paths, page
from .schema import validate_annotation, validate_sample

__all__ = [
    "Index",
    "build",
    "digest",
    "encode",
    "export_paths",
    "page",
    "sample",
    "transfer",
]


def sample(path, locator):
    return {
        "schema_version": 1,
        "id": digest([path, locator]),
        "path": path,
        "locator": locator,
        "split": None,
        "labels": [],
        "issues": [],
        "stats": {},
        "related": [],
        "annotations": [],
    }


_MANIFEST = pa.schema(
    [
        ("schema_version", pa.int8()),
        ("id", pa.string()),
        ("path", pa.string()),
        ("locator", pa.string()),
        ("split", pa.string()),
        ("labels", pa.list_(pa.string())),
        ("stats", pa.string()),
        ("hash", pa.string()),
        ("issues", pa.list_(pa.string())),
        ("related", pa.list_(pa.string())),
    ]
)
_ANNOTATIONS = pa.schema(
    [
        ("schema_version", pa.int8()),
        ("id", pa.string()),
        ("type", pa.string()),
        ("label", pa.string()),
        ("coordinates", pa.string()),
        ("geometry", pa.string()),
        ("extra", pa.string()),
        ("model_version", pa.string()),
        ("score", pa.float64()),
    ]
)


def _partition(folder, name, sequence, rows, schema):
    path = folder / name
    path.mkdir(exist_ok=True)
    file = path / f"part-{sequence:06}.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema), file, compression="zstd")


class Index(Records):
    def add(self, item, collection="examples"):
        item = portable(item)
        if collection == "examples":
            validate_sample(item)
        super().add(item, collection)

    def duplicates(self):
        result = {}
        for name, condition in (
            ("duplicate", "COUNT(*)>1"),
            ("split leakage", "COUNT(DISTINCT NULLIF(split,''))>1"),
        ):
            self.db.execute(
                f"""INSERT INTO tags
                SELECT 'issue',?,id FROM records WHERE collection='examples' AND hash IN
                  (SELECT hash FROM records WHERE collection='examples' AND hash IS NOT NULL
                   GROUP BY hash HAVING {condition})""",
                (name,),
            )
            count, groups = self.db.execute(
                """SELECT count(*),count(DISTINCT hash) FROM tags JOIN records USING(id)
                WHERE category='issue' AND tags.name=? AND collection='examples'""",
                (name,),
            ).fetchone()
            result[name] = (count, groups)
        return result

    def previews(self):
        remaining = 1024 * 1024
        for (body,) in self.db.execute(
            "SELECT body FROM records WHERE collection='examples' ORDER BY path,id LIMIT 100"
        ):
            size = len(body.encode())
            if size > remaining:
                continue
            remaining -= size
            yield self.record(body)

    def publish(self, folder, coverage):
        count = 0
        parts = {"manifest": 0, "annotations": 0, "layers": 0}
        batches = {name: [] for name in parts}
        sizes = dict(parts)

        def append(name, row, schema, finish=False):
            batch = batches[name]
            if row is not None:
                batch.append(row)
                sizes[name] += len(encode(row))
            if batch and (
                finish or len(batch) >= 4096 or sizes[name] >= 4 * 1024 * 1024
            ):
                _partition(folder, name, parts[name], batch, schema)
                parts[name] += 1
                batch.clear()
                sizes[name] = 0

        for (body,) in self.db.execute(
            "SELECT body FROM records WHERE collection='examples' ORDER BY path,id"
        ):
            item = self.record(body)
            count += 1
            append(
                "manifest",
                {
                    k: encode(item[k]) if k in {"locator", "stats"} else item.get(k)
                    for k in _MANIFEST.names
                },
                _MANIFEST,
            )
            for annotation in item["annotations"]:
                row = validate_annotation(annotation)
                append(
                    "annotations",
                    row
                    | {
                        "geometry": encode(row["geometry"]),
                        "extra": encode(row["extra"]),
                    },
                    _ANNOTATIONS,
                )
        layer_schema = pa.schema(
            [
                ("schema_version", pa.int8()),
                ("id", pa.string()),
                ("name", pa.string()),
                ("path", pa.string()),
                ("dtype", pa.string()),
                ("params", pa.int64()),
                ("data_json", pa.string()),
            ]
        )
        for (body,) in self.db.execute(
            "SELECT body FROM records WHERE collection='layers' ORDER BY name,id"
        ):
            append(
                "layers",
                json.loads(body) | {"schema_version": 1, "data_json": body},
                layer_schema,
            )
        append("layers", None, layer_schema, True)
        append("manifest", None, _MANIFEST, True)
        append("annotations", None, _ANNOTATIONS, True)
        self.db.execute(
            "INSERT INTO metadata VALUES (?)",
            (encode({"coverage": coverage, "count": count}),),
        )
        self.db.commit()
        return [
            {
                "kind": name,
                "schema_version": 1,
                "path": f"{folder.name}/{name}",
                "parts": n,
            }
            for name, n in parts.items()
            if n
        ] + [
            {
                "kind": "index",
                "schema_version": 1,
                "path": f"{folder.name}/index.sqlite",
            }
        ]


@contextmanager
def build(output, report):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(output) if output is not None else Path(temp)
        revision = uuid.uuid4().hex
        folder = root / revision
        folder.mkdir(parents=True, mode=0o700)
        with closing(sqlite3.connect(folder / "index.sqlite")) as db:
            db.executescript(TABLES)
            index = Index(db)
            yield index
            if report.get("kind") != "model":
                report["previews"] = list(index.previews())
            if output is not None:
                report["sidecars"] = index.publish(folder, report["coverage"]["sample"])
        if output is not None:
            marker = folder / "current"
            marker.write_text(revision)
            marker.replace(root / "current")


def transfer(output):
    """Export bounded portable partitions from a freshly built local index."""
    root = Path(output)
    revision = (root / "current").read_text()
    if not re.fullmatch("[a-f0-9]{32}", revision):
        raise ValueError("Invalid revision")
    folder = root / revision
    dest = folder / "records"
    dest.mkdir()
    parts = total = 0
    data = bytearray()

    def flush():
        nonlocal parts
        (dest / f"part-{parts:06}.jsonl").write_bytes(data)
        parts += 1
        data.clear()

    uri = (folder / "index.sqlite").absolute().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        records = Records(db)
        for collection, body in db.execute(
            "SELECT collection,body FROM records ORDER BY collection,id"
        ):
            item = (
                records.record(body) if collection == "examples" else json.loads(body)
            )
            line = encode([collection, item]).encode() + b"\n"
            if len(line) > 1024**2 + 1024:
                raise ValueError("Indexed row exceeds transfer limit")
            if len(data) + len(line) > 2 * 1024**2:
                flush()
            data.extend(line)
            total += 1
    if data or not parts:
        flush()
    return {
        "schema_version": 1,
        "kind": "records",
        "path": f"{revision}/records",
        "parts": parts,
        "rows": total,
    }
