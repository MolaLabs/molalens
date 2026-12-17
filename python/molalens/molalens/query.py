"""Build a query index from approved JSON records and read stable windows."""

import base64
import csv
import hashlib
import io
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any


def encode(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def digest(value: Any) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


TABLES = """
CREATE TABLE records (
  collection TEXT NOT NULL, id TEXT NOT NULL, path TEXT NOT NULL, split TEXT NOT NULL,
  length INTEGER NOT NULL, size_bytes INTEGER NOT NULL, name TEXT NOT NULL, params INTEGER NOT NULL,
  hash TEXT, search TEXT, body TEXT NOT NULL,
  PRIMARY KEY(collection, id)
) WITHOUT ROWID;
CREATE INDEX source ON records(collection,path,id);
CREATE INDEX partition ON records(collection,split,id);
CREATE INDEX content ON records(collection,hash,id);
CREATE INDEX lengths ON records(collection,length,id);
CREATE INDEX layer_sizes ON records(collection,params,id);
CREATE INDEX names ON records(collection,name,id);
CREATE INDEX sizes ON records(collection,size_bytes,id);
CREATE TABLE tags(category TEXT, name TEXT, id TEXT, PRIMARY KEY(category,name,id)) WITHOUT ROWID;
CREATE INDEX by_sample ON tags(id,category,name);
CREATE TABLE metadata(body TEXT);
"""


class Records:
    def __init__(self, db: sqlite3.Connection, *, searchable: bool = True):
        self.db = db
        self.searchable = searchable

    def add(self, item: dict[str, Any], collection: str = "examples") -> None:
        if collection == "examples":
            for tag, key in (("class", "labels"), ("issue", "issues")):
                self.db.executemany(
                    "INSERT OR IGNORE INTO tags VALUES(?,?,?)",
                    ((tag, label, item["id"]) for label in item[key]),
                )
        body = encode(item)
        if len(body.encode()) > 1024 * 1024:
            raise ValueError("A record exceeds the 1 MiB index limit.")
        search = None
        if self.searchable:
            search = encode(
                [
                    item[key]
                    for key in (
                        "id",
                        "name",
                        "path",
                        "labels",
                        "text",
                        "turns",
                        "values",
                    )
                    if key in item
                ]
            ).casefold()
        self.db.execute(
            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                collection,
                item["id"],
                item.get("path", item.get("name", "")),
                item.get("split") or "",
                item.get("length", -1),
                item.get("size_bytes") or 0,
                item.get("name", item.get("path", "")),
                item.get("params") or 0,
                item.get("hash"),
                search,
                body,
            ),
        )

    def duplicates(self) -> dict[str, tuple[int, int]]:
        """Compute global equality tags over all loaded source partitions."""
        result: dict[str, tuple[int, int]] = {}
        for name, condition in (
            ("duplicate", "COUNT(*)>1"),
            ("split leakage", "COUNT(DISTINCT NULLIF(split,''))>1"),
        ):
            self.db.execute(
                f"""INSERT OR IGNORE INTO tags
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

    def record(self, body: str) -> dict[str, Any]:
        record = json.loads(body)
        record["issues"] = [
            row[0]
            for row in self.db.execute(
                "SELECT name FROM tags WHERE id=? AND category='issue'", (record["id"],)
            )
        ]
        return record


def _cursor(key: str, direction: str, value: str | int, identifier: str) -> str:
    return base64.urlsafe_b64encode(
        encode([key, direction, value, identifier]).encode()
    ).decode()


def _decode(cursor: str, key: str) -> tuple[str, str | int, str]:
    try:
        if len(cursor) > 16384:
            raise ValueError
        signature, direction, value, identifier = json.loads(
            base64.urlsafe_b64decode(cursor)
        )
        if (
            signature != key
            or direction not in ("next", "previous")
            or not isinstance(value, (int, str))
            or not isinstance(identifier, str)
        ):
            raise ValueError
        return direction, value, identifier
    except (ValueError, TypeError):
        raise ValueError("Invalid cursor. Reopen this query.") from None


def _number(body: str, column: str) -> float | int | None:
    value = json.loads(body)
    if column == "__length__":
        return value.get("length")
    item = value.get("values", {}).get(column)
    if isinstance(item, str):
        return len(item)
    return float(item) if type(item) in (float, int) else None


def page(
    output: Path | str,
    collection: str = "examples",
    *,
    q: str = "",
    label: str | None = None,
    split: str | None = None,
    path_filter: str | None = None,
    issue: str | None = None,
    sort: str = "id",
    descending: bool = False,
    cursor: str | None = None,
    limit: int = 50,
    selected: str | None = None,
    column: str | None = None,
    low: float | None = None,
    high: float | None = None,
    high_inclusive: bool = False,
    revision: str | None = None,
    hash: str | None = None,
) -> dict[str, Any]:
    """Read one globally sorted window and an optional selected record."""
    root = Path(output)
    revision = revision or (root / "current").read_text()
    if not re.fullmatch("[a-f0-9]{32}", revision):
        raise ValueError("Invalid revision")
    if collection not in {"examples", "files", "classes", "columns", "layers"}:
        raise ValueError("Unknown collection")
    if (
        sort not in {"id", "path", "length", "split", "size_bytes", "name", "params"}
        or not 1 <= limit <= 200
    ):
        raise ValueError("Unknown ordering or invalid limit")
    clauses = ["collection=?"]
    args: list[Any] = [collection]
    if q:
        clauses.append("instr(search,?)>0")
        args.append(q.casefold())
    for key, value in (("split", split), ("path", path_filter), ("hash", hash)):
        if value is not None:
            clauses.append(key + "=?")
            args.append(value)
    for category, value in (("class", label), ("issue", issue)):
        if value is not None:
            clauses.append("id IN (SELECT id FROM tags WHERE category=? AND name=?)")
            args.extend((category, value))
    if column:
        for comparison, bound in ((">=", low), ("<=" if high_inclusive else "<", high)):
            if bound is not None:
                clauses.append(f"numeric_value(body,?) {comparison} ?")
                args.extend((column, float(bound)))
    base = " FROM records WHERE " + " AND ".join(clauses)
    key = digest([revision, base, args, sort, descending])
    by_tag = (
        collection == "examples"
        and sort == "id"
        and len(clauses) == 2
        and (label is not None or issue is not None)
    )
    if by_tag:
        # Keep the tag index first so the window stops without materializing every matching ID.
        base = " FROM tags CROSS JOIN records USING (id) WHERE collection=? AND category=? AND tags.name=?"
    db_path = root / revision / "index.sqlite"
    with closing(
        sqlite3.connect(db_path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.create_function("numeric_value", 2, _number, deterministic=True)
        meta = json.loads(db.execute("SELECT body FROM metadata").fetchone()[0])
        if column and (low is not None or high is not None) and meta.get("sample_only"):
            base += " AND id IN (SELECT id FROM tags WHERE category='scope' AND name='sample')"
        if by_tag:
            count = db.execute(
                "SELECT count(*) FROM tags WHERE category=? AND name=?", args[1:]
            ).fetchone()[0]
        elif len(clauses) == 1 and collection == "examples":
            count = meta["count"]
        else:
            count = db.execute("SELECT count(*)" + base, args).fetchone()[0]
        record = None
        if selected:
            row = db.execute(
                "SELECT body" + base + " AND id=?", [*args, selected]
            ).fetchone()
            if row:
                record = Records(db).record(row[0])
        reverse = False
        if cursor:
            direction, value, identifier = _decode(cursor, key)
            reverse = direction == "previous"
            comparison = "<" if descending != reverse else ">"
            if sort == "id":
                base += f" AND id {comparison} ?"
                args.append(identifier)
            else:
                base += f" AND ({sort},id) {comparison} (?,?)"
                args.extend((value, identifier))
        order = "DESC" if descending != reverse else "ASC"
        ordering = f"id {order}" if sort == "id" else f"{sort} {order},id {order}"
        rows = db.execute(
            f"SELECT {sort},id,body" + base + f" ORDER BY {ordering} LIMIT ?",
            [*args, limit + 1],
        )
        items: list[dict[str, Any]] = []
        size = 0
        first = last = None
        more = False
        for v, i, body in rows:
            size += len(body.encode())
            if len(items) >= limit or size > 2 * 1024 * 1024:
                more = True
                break
            first = first or (v, i)
            last = (v, i)
            items.append(Records(db).record(body))
        before, after = bool(cursor), more
        if reverse:
            items.reverse()
            first, last = last, first
            before, after = after, before
        return {
            "items": items,
            "count": count,
            "revision": revision,
            "selected": record,
            "coverage": meta["coverage"],
            "previous": _cursor(key, "previous", *first) if first and before else None,
            "next": _cursor(key, "next", *last) if last and after else None,
        }


def export_paths(output: Path | str, stream: Any, issue: str = "split leakage") -> None:
    """Write all affected paths in one index revision to a CSV stream."""
    for chunk in path_batches(output, issue):
        stream.write(chunk)


def path_batches(output: Path | str, issue: str) -> Iterator[str]:
    """Visit an immutable index once, keeping only the next CSV chunk in memory."""
    root = Path(output)
    revision = (root / "current").read_text()
    if not re.fullmatch("[a-f0-9]{32}", revision):
        raise ValueError("Invalid revision")
    source = (
        root / revision / "index.sqlite"
    ).absolute().as_uri() + "?mode=ro&immutable=1"
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["path", "locator", "split", "sha256"])
    with closing(sqlite3.connect(source, uri=True, check_same_thread=False)) as db:
        rows = db.execute(
            """SELECT path,body,split,hash FROM records
               WHERE collection='examples' AND id IN (
                 SELECT id FROM tags WHERE category='issue' AND name=?
               ) ORDER BY path,id""",
            (issue,),
        )
        for path, body, split, checksum in rows:
            values = (path, encode(json.loads(body)["locator"]), split, checksum or "")
            writer.writerow(
                [
                    "'" + v
                    if v.startswith(("=", "+", "-", "@", "\t", "\r", "\n"))
                    else v
                    for v in values
                ]
            )
            if stream.tell() >= 65536:
                yield stream.getvalue()
                stream.seek(0)
                stream.truncate()
        if stream.tell():
            yield stream.getvalue()
