"""Combine model files and measure weights without loading a model."""

from __future__ import annotations

import json
import math
from itertools import islice
from pathlib import Path

from moladata._data import align_tensors, finish_diff

from ._tensors import (
    RangeSource,
    Tensor,
    coverage,
    distance,
    measure,
    selected_file,
    storages,
    tensor,
)

_MAX_LAYERS = 16384
_MAX_SHARDS = 256
_MAX_METADATA = 8 << 20


def _json(root, name, remote):
    if remote is not None:
        source = remote[name]
        if source.size > _MAX_METADATA:
            raise ValueError("Metadata exceeds 8 MiB")
        step = 4 << 20
        raw = b"".join(
            source.read(offset, min(source.size - offset, step))
            for offset in range(0, source.size, step)
        )
    else:
        file = selected_file(root, name)
        with file.open("rb") as stream:
            raw = stream.read(_MAX_METADATA + 1)
    if len(raw) > _MAX_METADATA:
        raise ValueError("Metadata exceeds 8 MiB")
    try:
        result = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid model metadata JSON") from exc
    if not isinstance(result, dict):
        raise TypeError("Expected a model metadata object")
    return result


def _configuration(folder, spec, warnings, files, remote):
    declared = spec.setdefault("declared", {})
    inferred = spec.setdefault("inferred", {})
    if "config.json" in files:
        config = _json(folder, "config.json", remote)
        for key in (
            "model_type",
            "num_labels",
            "vocab_size",
            "max_position_embeddings",
            "num_channels",
            "image_size",
        ):
            value = config.get(key)
            if (
                type(value) is int
                and 0 < value < 2**53
                or key == "model_type"
                and isinstance(value, str)
                and len(value) <= 256
                or (
                    key == "image_size"
                    and isinstance(value, list)
                    and len(value) == 2
                    and all(type(i) is int and 0 < i < 2**32 for i in value)
                )
            ):
                declared[key] = value
        if config.get("auto_map"):
            warnings.append("Model declares custom code. No code was loaded.")
        names = config.get("architectures", [])
        if isinstance(names, list):
            names = [n for n in names[:32] if isinstance(n, str) and len(n) <= 256]
            declared["architectures"] = names
            if any(
                n.endswith(("ForCausalLM", "ForConditionalGeneration")) for n in names
            ):
                inferred.update(
                    task="text-generation",
                    input_modality="text",
                    output_modality="text",
                )
            elif any(n.endswith("ForImageClassification") for n in names):
                inferred.update(
                    task="classification",
                    input_modality="image",
                    output_modality="class",
                )
            elif any(n.endswith("ForSequenceClassification") for n in names):
                inferred.update(
                    task="classification",
                    input_modality="text",
                    output_modality="class",
                )
        labels = config.get("id2label", {})
        if (
            isinstance(labels, dict)
            and 0 < len(labels) <= 4096
            and all(
                isinstance(labels.get(str(i)), str) and len(labels[str(i)]) <= 128
                for i in range(len(labels))
            )
        ):
            declared["classes"] = [labels[str(i)] for i in range(len(labels))]
    if "tokenizer.json" in files:
        try:
            tokenizer = _json(folder, "tokenizer.json", remote)
        except (TypeError, ValueError) as exc:
            warnings.append(f"Tokenizer unavailable. {exc}")
            return
        model = tokenizer.get("model")
        vocab = model.get("vocab") if isinstance(model, dict) else None
        if isinstance(vocab, dict) and all(
            type(i) is int and i >= 0 for i in vocab.values()
        ):
            ids = list(vocab.values())
        elif isinstance(vocab, list):
            ids = list(range(len(vocab)))
        else:
            warnings.append("Tokenizer vocabulary unavailable")
            return
        extra = tokenizer.get("added_tokens")
        if isinstance(extra, list):
            ids.extend(
                t["id"]
                for t in extra
                if isinstance(t, dict) and type(t.get("id")) is int and t["id"] >= 0
            )
        if ids:
            spec.setdefault("measured", {}).update(
                tokenizer_size=len(set(ids)), max_token_id=max(ids)
            )


def _parts(folder, report, remote):
    names = (
        sorted(n for n in remote if "/" not in n)
        if remote is not None
        else sorted(islice((p.name for p in folder.iterdir()), 4097))
    )
    if len(names) > 4096:
        raise ValueError("Select a model folder with at most 4096 entries")
    _configuration(folder, report["spec"], report["warnings"], names, remote)
    indexes = [
        n for n in names if n.endswith((".safetensors.index.json", ".bin.index.json"))
    ]
    if indexes:
        index = _json(folder, indexes[0], remote)
        weights = index.get("weight_map")
        if (
            not isinstance(weights, dict)
            or not weights
            or not all(
                isinstance(v, str) and v.endswith((".safetensors", ".bin"))
                for v in weights.values()
            )
        ):
            raise ValueError("Invalid shard map")
        if len(weights) > _MAX_LAYERS:
            raise ValueError("Shard map exceeds layer limit")
        if len(indexes) > 1:
            report["warnings"].append(f"Multiple shard indexes. Using {indexes[0]}.")
        return sorted(set(weights.values())), weights
    for suffix in (
        (".safetensors",),
        (".onnx",),
        (".pt", ".pt2", ".pth", ".gguf", ".pkl", ".bin", ".joblib"),
        (".xgb", ".ubj"),
        ("model.json", "model.txt"),
    ):
        files = [n for n in names if n.lower().endswith(suffix)]
        if files:
            if len(files) > 1 and suffix != (".safetensors",):
                raise ValueError("Select one model or a folder with a shard index")
            return files, None
    raise ValueError("No supported model files")


def _interface(report):
    structure = report["structure"]
    spec = report["spec"]
    inferred = spec.setdefault("inferred", {})
    declared = spec.setdefault("declared", {})
    spec.setdefault("confirmed", {})
    for key in ("inputs", "outputs", "columns", "feature_names"):
        if structure.get(key):
            declared["columns" if key == "feature_names" else key] = structure[key]
    if structure["format"] in ("xgboost", "lightgbm"):
        if structure.get("objective") in ("binary", "multiclass", "multiclassova"):
            inferred["task"] = "classification"
        elif structure.get("objective") == "regression":
            inferred["task"] = "regression"
        inferred["input_modality"] = "tabular"
    inputs = declared.get("inputs", [])
    if len(inputs) == 1:
        shape = inputs[0].get("shape") or []
        if len(shape) == 4 and (shape[1] in (1, 3, 4) or shape[3] in (1, 3, 4)):
            inferred.setdefault("input_modality", "image")
        elif len(shape) == 2 and inputs[0].get("name") == "input_ids":
            inferred.setdefault("input_modality", "text")
    modality = declared.get("input_modality") or inferred.get("input_modality")
    if modality:
        report["modalities"] = [modality]


def _load(
    path: Path, report: dict, remote: dict[str, RangeSource] | None = None
) -> tuple[list[dict], dict[str, Tensor]]:
    from .probe import probe, probe_reader

    folder = len(remote) > 1 if remote is not None else path.is_dir()
    if folder:
        names, index = _parts(path, report, remote)
    else:
        names, index = list(remote) if remote is not None else [path.name], None
    if len(names) > _MAX_SHARDS:
        raise ValueError("Too many model shards")
    layers = []
    seen = set()
    tensors = {}
    shards = []
    for name in names:
        source = None
        if remote is not None:
            if name not in remote:
                raise ValueError(
                    "Referenced shard is missing from the selected inventory"
                )
            file = Path(name)
            source = remote[name]
            part = probe_reader(name, source.size, source.read) if folder else report
            if part["structure"]["format"] not in {"safetensors", "gguf"}:
                raise ValueError("Expected safetensors or GGUF metadata")
        else:
            file = selected_file(path, name) if folder else path
            part = probe(file) if folder else report
        info = part["structure"]
        if part["kind"] != "model":
            raise ValueError("Expected a model file")
        if folder:
            report["warnings"].extend(part["warnings"][:4])
            if not shards:
                report["structure"] = {
                    k: v
                    for k, v in info.items()
                    if k not in ("members", "layers", "storage_order")
                }
            elif info["format"] != report["structure"]["format"]:
                raise ValueError("Shard formats disagree")
        try:
            storage = {} if source else storages(file, info)
        except (ValueError, OSError, OverflowError) as exc:
            storage = {}
            report["warnings"].append(
                str(exc) if isinstance(exc, ValueError) else "Cannot read storage"
            )
        items = info.get("layers", [])
        if len(layers) + len(items) > _MAX_LAYERS:
            raise ValueError("Model exceeds the tensor limit")
        shards.append(
            {
                "path": name,
                "tensors": len(items),
                "size_bytes": source.size if source else file.stat().st_size,
            }
        )
        for item in items:
            key = item["name"]
            if key in seen:
                raise ValueError("Duplicate tensor name")
            seen.add(key)
            if index is not None and index.get(key) != name:
                raise ValueError("Unexpected tensor in shard")
            shape = item["shape"]
            if len(shape) > 32 or any(
                type(n) is not int or n < 0 or n > 2**53 - 1 for n in shape
            ):
                raise ValueError("Invalid tensor shape")
            count = math.prod(shape)
            if count > 2**53 - 1:
                raise ValueError("Oversized tensor shape")
            layer = {
                k: item[k]
                for k in (
                    "name",
                    "shape",
                    "dtype",
                    "storage",
                    "stride",
                    "storage_offset",
                )
                if k in item
            }
            layer.update(path=name, params=count)
            layers.append(layer)
            try:
                ref = tensor(file, item, storage, allow_external=folder, remote=source)
                tensors[key] = ref
                if ref.path != file:
                    layer["external"] = ref.path.relative_to(path).as_posix()
            except (ValueError, OverflowError, OSError) as exc:
                layer["reason"] = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    else "Cannot read tensor storage"
                )
    if index is not None and seen != index.keys():
        raise ValueError("Shard index names a missing tensor")
    info = report["structure"]
    info.pop("members", None)
    info.pop("storage_order", None)
    info["shards"] = shards
    report["warnings"] = list(dict.fromkeys(report["warnings"]))
    _interface(report)
    return layers, tensors


def inspect(
    path: Path,
    report: dict,
    *,
    full=False,
    seed=42,
    limit=1000,
    output=None,
    select=None,
    remote: dict[str, RangeSource] | None = None,
) -> dict:
    """Measure readable tensors in a selected model or folder."""
    path = Path(path)
    layers, tensors = _load(path, report, remote)
    report["settings"].update(
        seed=seed, full=full, limit=limit, operation="check" if full else "sample"
    )
    if select:
        report["settings"]["layer"] = select
    total = sum(item["params"] for item in layers)
    processed = bad = 0
    limit = min(max(limit, 1), 512)
    selected = (
        layers
        if not select
        else [
            v
            for v in layers
            if v["name"] == select or v["name"].startswith(select + ".")
        ]
    )
    if select and not selected:
        raise ValueError("Unknown layer")
    chosen = selected if full else selected[:limit]
    for layer in chosen:
        name = layer["name"]
        if name in tensors:
            item = tensors[name]
            if item.remote and not item.remote.fits(item.count, item.width, full):
                layer["reason"] = "Tensor sample exceeds the remaining read budget"
                continue
            try:
                stats = measure(item, full, seed)
            except (OSError, ValueError, OverflowError):
                layer["reason"] = "Cannot read tensor values"
                continue
            layer["stats"] = stats
            processed += stats["coverage"]["processed"]
            bad += stats["nan"] + stats["inf"]
    if layers:
        report["stats"].update(params=total, tensors=len(layers))
        report["capabilities"].append("layers")
        report["coverage"]["layers"] = coverage(
            "tensor headers", len(layers), len(layers)
        )
        report["coverage"]["values"] = coverage(
            "all values" if full else "first layers, seeded blocks", processed, total
        )
        if report["structure"].get("metadata_complete") is False:
            for field in ("layers", "values"):
                report["coverage"][field].update(total=None, complete=False)
        report["checks"].append(
            {
                "name": "Weights are finite",
                "status": "fail"
                if bad
                else "pass"
                if processed and report["coverage"]["values"]["complete"]
                else "unknown",
                "message": f"{bad} nonfinite among {processed} of {total} recovered values"
                if processed
                else "No readable values",
                "coverage": report["coverage"]["values"],
            }
        )
        if any("reason" in item for item in layers):
            report["warnings"].append(
                "Some tensor values are unavailable. See each layer for the reason."
            )
        report["coverage"]["sample"] = report["coverage"]["values"]
        for layer in layers:
            layer["id"] = layer["name"]
            layer["share"] = layer["params"] / total if total else None
        if len(selected) > limit:
            report["warnings"].append(f"Showing {limit} of {len(selected)} tensors")
        report["structure"]["layers"] = selected[:limit]
    else:
        report["coverage"]["sample"] = coverage("structure only", 0, None)
    if output is not None:
        from .index import build

        shards = {row["path"]: row for row in report["structure"]["shards"]}
        if remote is not None:
            for rel, source in remote.items():
                if not any(part.startswith(".") for part in Path(rel).parts):
                    shards.setdefault(rel, {"path": rel, "size_bytes": source.size})
        elif path.is_dir():
            import os

            for current, dirs, names in os.walk(path, followlinks=False):
                dirs[:] = sorted(n for n in dirs if not n.startswith("."))
                for name in sorted(names):
                    file = Path(current) / name
                    if name.startswith(".") or file.is_symlink() or not file.is_file():
                        continue
                    rel = file.relative_to(path).as_posix()
                    shards.setdefault(
                        rel, {"path": rel, "size_bytes": file.stat().st_size}
                    )
                    if len(shards) > 10_000:
                        raise ValueError("Model file index exceeds 10,000 files")
        with build(output, report) as index:
            for layer in layers:
                index.add(layer, "layers")
            for shard in shards.values():
                index.add(shard | {"id": shard["path"]}, "files")
    if report["structure"].get("nodes"):
        report["capabilities"].append("graph")
    return report


def _checkpoint(path):
    from .probe import probe

    if path.is_dir():
        report = {"structure": {}, "warnings": [], "spec": {}}
    else:
        report = probe(path)
    layers, tensors = _load(path, report)
    if not layers:
        raise ValueError("Checkpoint has no readable layer metadata")
    if report["structure"].get("metadata_complete") is False:
        raise ValueError(
            "Incomplete checkpoint metadata. Tensor membership is uncertain."
        )
    return layers, tensors


def diff(before, after) -> dict:
    """Compare two checkpoints by tensor name and shape.

    >>> diff("before.safetensors", "after.safetensors")["layers"][0]["name"]
    'after'
    """
    before, after = Path(before), Path(after)
    left, a = _checkpoint(before)
    right, b = _checkpoint(after)
    rows = json.loads(align_tensors(json.dumps(left), json.dumps(right)))
    for row in rows:
        if row["status"] == "aligned":
            name = row["name"]
            row.update(distance(a[name], b[name]))
    return json.loads(finish_diff(before.name, after.name, json.dumps(rows)))
