"""Combine independently checked shards without promoting local distributions to global ones."""

import hashlib
import re
import sqlite3
import struct
from collections.abc import Iterator
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def combine(
    previous: dict[str, Any] | None,
    part: dict[str, Any],
    done: int,
    total: int,
    size: int,
) -> dict[str, Any]:
    """Keep the first sample and accumulate only additive, complete shard checks."""
    sample = part["coverage"]["sample"]
    if part["kind"] != "dataset" or not sample["complete"]:
        raise ValueError("The partition did not finish. Choose smaller shards.")
    result = deepcopy(previous or part)
    if result["structure"].get("fields") != part["structure"].get("fields"):
        raise ValueError("The partition schema changed. Review the shards separately.")
    scope = result["coverage"]
    rows = scope.get("scan", {}).get("processed", 0) + sample["processed"]
    scope["scan"] = {
        "unit": "records",
        "method": "partition scan",
        "processed": rows,
        "total": rows if done == total else None,
        "complete": done == total,
    }
    scope["inventory"] = {
        "unit": "files",
        "method": "path order",
        "processed": done,
        "total": total,
        "complete": done == total,
    }
    scope["sample"] = scope["sample"] | {
        "method": "first partition",
        "complete": False,
        "total": scope["scan"]["total"],
    }
    result["structure"]["rows"] = scope["scan"]["total"]
    if not previous:
        result["warnings"].append(
            "Examples and distributions cover the first partition."
        )
        result["source"] = {"name": "folder", "size_bytes": size, "files": total}
        result["spec"]["source"] = "folder"
        result["settings"]["partitioned"] = True
        result["sidecars"] = []
    else:
        for key in ("bytes", "processed_bytes", "files", "reads"):
            result["transfer"][key] += part["transfer"][key]
    result["transfer"].update(total_files=total, total_bytes=size)
    current = {c["name"]: c for c in part["checks"]}
    for check in result["checks"]:
        name = check["name"]
        if (
            name in {"duplicate", "split leakage"}
            or name not in current
            or current[name].get("count") is None
            or check.get("count") is None
        ):
            check.update(
                status="unknown",
                count=None,
                groups=None,
                message="No global result across partitions",
                coverage=scope["scan"] | {"complete": False},
            )
            continue
        count = check["count"] + (current[name]["count"] if previous else 0)
        state = (
            "fail"
            if "fail" in (check["status"], current[name]["status"])
            else "warning"
            if count
            else "pass"
        )
        check.update(
            count=count,
            status=state,
            coverage=scope["scan"],
            message=f"{count} affected",
        )
    return result


# One SHA-256, multiplicity, split presence and two non-empty split fingerprints.
_GROUP = struct.Struct(">32sQB32s32s")
BATCH_GROUPS = 512
BATCH_BYTES = BATCH_GROUPS * _GROUP.size


def _fingerprint(value: str | None) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest() if value else bytes(32)


def hash_batches(root: Path) -> Iterator[bytes]:
    """Stream ordered groups from a fresh Lens index. Raw fields stay in the parser."""
    revision = (root / "current").read_text()
    if not re.fullmatch("[a-f0-9]{32}", revision):
        raise ValueError("Invalid index revision")
    source = (root / revision / "index.sqlite").absolute().as_uri()
    with closing(sqlite3.connect(source + "?mode=ro&immutable=1", uri=True)) as db:
        groups = db.execute(
            """SELECT hash, count(*), min(nullif(split,'')), max(nullif(split,''))
               FROM records WHERE collection='examples' AND hash IS NOT NULL
               GROUP BY hash ORDER BY hash"""
        )
        batch = bytearray()
        for key, count, first, last in groups:
            if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
                raise ValueError("Invalid sample hash")
            batch.extend(
                _GROUP.pack(
                    bytes.fromhex(key),
                    count,
                    int(first is not None),
                    _fingerprint(first),
                    _fingerprint(last),
                )
            )
            if len(batch) == BATCH_BYTES:
                yield bytes(batch)
                batch.clear()
        if batch:
            yield bytes(batch)


def unpack_hashes(batch: bytes) -> Iterator[tuple[bytes, int, str | None, str | None]]:
    """Validate one frame without accepting variable-length input from the parser."""
    if not 0 < len(batch) <= BATCH_BYTES or len(batch) % _GROUP.size:
        raise ValueError("Invalid hash batch length")
    for key, count, known, first, last in _GROUP.iter_unpack(batch):
        if (
            not 0 < count <= 2**53 - 1
            or known not in (0, 1)
            or not known
            and (first != bytes(32) or last != bytes(32))
            or count == 1
            and first != last
        ):
            raise ValueError("Invalid hash group")
        yield key, count, first.hex() if known else None, last.hex() if known else None


@dataclass(frozen=True)
class Equality:
    processed: int
    duplicate_count: int
    duplicate_groups: int
    leakage_count: int
    leakage_groups: int
    multiple_splits: bool


def complete_checks(
    report: dict[str, Any],
    totals: Equality,
    previews: dict[str, tuple[bool, bool]],
) -> None:
    """Apply cross-partition equality checks only with complete hash coverage."""
    coverage = report["coverage"]["scan"]
    if not coverage["complete"] or totals.processed != coverage["processed"]:
        report["warnings"].append(
            "Global equality checks require a complete content hash for every record."
        )
        return
    for check in report["checks"]:
        name = check["name"]
        if name == "duplicate":
            affected, groups = totals.duplicate_count, totals.duplicate_groups
        elif name == "split leakage":
            if not totals.multiple_splits:
                check["message"] = "At least two known splits are required"
                continue
            affected, groups = totals.leakage_count, totals.leakage_groups
        else:
            continue
        check.update(
            status=("warning" if name == "duplicate" else "fail")
            if affected
            else "pass",
            count=affected,
            groups=groups,
            coverage=coverage,
            message=f"{affected} affected in {groups} groups",
        )
    for sample in report["previews"]:
        key = sample.get("hash")
        if key in previews:
            duplicate, leaked = previews[key]
            for name, found in (("duplicate", duplicate), ("split leakage", leaked)):
                if found and name not in sample["issues"]:
                    sample["issues"].append(name)
            sample["issues"].sort()
