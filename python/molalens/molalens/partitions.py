"""Combine independently checked shards without promoting local distributions to global ones."""

import re
from copy import deepcopy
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


def merge_hashes(
    previous: dict[str, list[Any]] | None,
    examples: list[dict[str, Any]],
    count: int,
) -> dict[str, list[Any]] | None:
    """Checkpoint counts and split membership without retaining raw rows."""
    if previous is None or count != len(examples):
        return None
    groups = deepcopy(previous)
    for row in examples:
        key = row.get("hash")
        split = row.get("split") or ""
        if (
            not isinstance(key, str)
            or not re.fullmatch("[a-f0-9]{64}", key)
            or not isinstance(split, str)
            or len(split) > 128
        ):
            return None
        group = groups.setdefault(key, [0, split, False])
        group[0] += 1
        if split:
            group[1] = group[1] or split
            group[2] = group[2] or group[1] != split
        if len(groups) > 8192:
            return None
    return groups


def complete_checks(
    report: dict[str, Any], groups: dict[str, list[Any]] | None
) -> None:
    """Resolve equality checks only when every partition supplied every hash."""
    coverage = report["coverage"]["scan"]
    if groups is None or sum(v[0] for v in groups.values()) != coverage["processed"]:
        report["warnings"].append(
            "Global duplicate checks need all hashes and at most 8,192 distinct groups. Run lens inspect --full locally."
        )
        return
    splits = {v[1] for v in groups.values() if v[1]}
    for check in report["checks"]:
        name = check["name"]
        if name == "duplicate":
            sizes = [v[0] for v in groups.values() if v[0] > 1]
        elif name == "split leakage":
            sizes = [v[0] for v in groups.values() if v[2]]
            if not sizes and len(splits) < 2:
                check["message"] = "At least two known splits are required"
                continue
        else:
            continue
        affected = sum(sizes)
        check.update(
            status=("warning" if name == "duplicate" else "fail")
            if affected
            else "pass",
            count=affected,
            groups=len(sizes),
            coverage=coverage,
            message=f"{affected} affected in {len(sizes)} groups",
        )
    for sample in report["previews"]:
        group = groups.get(sample.get("hash"))
        if group is not None:
            for name, found in (
                ("duplicate", group[0] > 1),
                ("split leakage", group[2]),
            ):
                if found and name not in sample["issues"]:
                    sample["issues"].append(name)
            sample["issues"].sort()


def join_hashes(
    previous: dict[str, list[Any]] | None,
    current: dict[str, list[Any]] | None,
) -> dict[str, list[Any]] | None:
    if previous is None or current is None:
        return None
    merged = deepcopy(previous)
    for key, (count, split, leaked) in current.items():
        group = merged.setdefault(key, [0, split, False])
        group[0] += count
        group[1] = group[1] or split
        group[2] = group[2] or leaked or bool(split and group[1] != split)
        if len(merged) > 8192:
            return None
    return merged
