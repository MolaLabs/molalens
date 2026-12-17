"""Image, semantic segmentation and vision-language measurements."""

from collections import Counter
from pathlib import Path
from random import Random

import numpy as np

from . import _data
from .media import color, load, mask_thumb, records, thumb
from .vision_report import VisionProfile


class Summary:
    def __init__(self, n, seed):
        self.acc = _data.Column(n, seed)
        self.buffer = []

    def add(self, value):
        self.buffer.append(value)
        if len(self.buffer) >= 1024:
            self.flush()

    def flush(self):
        if self.buffer:
            self.acc.add64(np.asarray(self.buffer, dtype=np.float64))
            self.buffer.clear()

    def result(self):
        self.flush()
        n, _, _, _, s = self.acc.result()
        if not n:
            return {"count": 0}
        sample = self.acc.sample()
        return {
            "count": n,
            "mean": s[0],
            "std": s[1],
            "min": int(s[2]),
            "max": int(s[3]),
            "median": float(np.median(sample)),
            "median_sample": len(sample),
        }


def text(value):
    if isinstance(value, list):
        return " ".join(str(part.get("text") or "") for part in value if isinstance(part, dict)).strip()
    return value.strip() if isinstance(value, str) else ""


def turns(row, caption, prompt, answer, messages, issues):
    if caption:
        content = text(row.get(caption))
        if not content:
            issues.append("missing caption")
        return [("caption", content)]
    if messages:
        chat = row.get(messages)
        if not isinstance(chat, list) or not chat:
            issues.append("missing conversation")
            return []
        pairs = []
        for item in chat:
            if not isinstance(item, dict) or item.get("role") not in (
                "system",
                "assistant",
                "user",
                "tool",
            ):
                if "invalid message" not in issues:
                    issues.append("invalid message")
                continue
            pairs.append((item["role"], text(item.get("content"))))
    else:
        pairs = [("user", text(row.get(prompt))), ("assistant", text(row.get(answer)))]
    dialogue = [(r, t) for r, t in pairs if r in ("user", "assistant")]
    if not any(r == "user" for r, _ in dialogue) or any(r == "user" and not t for r, t in dialogue):
        issues.append("missing prompt")
    if not dialogue or dialogue[-1][0] == "user" or any(r == "assistant" and not t for r, t in dialogue):
        issues.append("missing answer")
    if any(r != ("assistant" if i % 2 else "user") for i, (r, _) in enumerate(dialogue)):
        issues.append("out of order")
    return pairs


def check_mask(m, im, background, classes, issues):
    if im is None:
        issues.append("unpaired mask")
        return None, {}
    if im.size != m.size:
        issues.append("size mismatch")
        return None, {}
    a = np.asarray(m)
    if a.dtype.itemsize == 1:
        a = np.ascontiguousarray(a, dtype=np.uint8)
        counts = dict(_data.labels8(a))
    else:
        if a.min() < 0 or a.max() > 65535:
            issues.append("invalid class ID")
            return None, {}
        a = np.ascontiguousarray(a, dtype=np.uint16)
        counts = dict(_data.labels16(a))
    if background is not None and set(counts) == {background}:
        issues.append("empty mask")
    if classes and set(counts) - classes.keys() - {background}:
        issues.append("unknown class")
    return a, counts


def profile(
    dataset,
    *,
    image,
    mask,
    caption,
    prompt,
    answer,
    messages,
    id,
    classes,
    background,
    previews,
    root,
    max_pixels,
    sample_size,
    seed,
    batch_size,
    csv_types,
):
    if not 0 <= previews <= 64 or min(max_pixels, batch_size, sample_size) < 1:
        raise ValueError("Choose 0–64 previews and positive resource limits")
    if sum(bool(k) for k in (caption, messages, prompt or answer)) > 1 or bool(prompt) != bool(answer):
        raise ValueError("Choose caption, messages, or both prompt and answer")
    if (background is not None or classes) and not mask:
        raise ValueError("Specify a mask field for classes or background")
    classes = {int(k): str(v) for k, v in (classes or {}).items()}
    if any(not 0 <= k <= 65535 for k in classes) or (
        background is not None and not 0 <= background <= 65535
    ):
        raise ValueError("Class IDs must be in [0, 65535]")
    source = dataset.source
    fields = list(dict.fromkeys(k for k in (image, mask, caption, prompt, answer, messages, id) if k))
    if root is None and isinstance(source, (str, Path)):
        root = Path(source) if Path(source).is_dir() else Path(source).parent
    root = Path(root or ".").resolve()
    stats = {
        key: Summary(sample_size, seed)
        for key in ("width", "height", "turns", "prompt", "answer", "caption")
    }
    modes, formats, aspects = Counter(), Counter(), Counter()
    pixel_counts, occurrences = Counter(), Counter()
    roles, problems = Counter(), Counter()
    rgb = [0, 0, 0]
    squares = [0, 0, 0]
    brightness = np.zeros(32, dtype=np.uint64)
    language = bool(caption or prompt or messages)
    rows = readable = pixels = matched = complete = flagged = 0
    examples = []
    audit = []
    rng = Random(seed)
    for rows, row in enumerate(records(source, fields, batch_size, csv_types), 1):
        if not hasattr(row, "get"):
            raise TypeError("Pass records with named fields")
        ref = row.get(image)
        fallback = Path(ref).name if isinstance(ref, (str, Path)) and ref else f"Record {rows}"
        row_id = str(row.get(id) if id and row.get(id) is not None else fallback)[:120]
        issues = []
        im, fmt, mode = load(row.get(image), root, max_pixels, issues, "image")
        if im is not None:
            readable += 1
            w, h = im.size
            stats["width"].add(w)
            stats["height"].add(h)
            modes[mode] += 1
            formats[fmt] += 1
            aspects["landscape" if w > h else "portrait" if w < h else "square"] += 1
            pixels += w * h
            if im.mode != "RGB":
                im = im.convert("RGB")
            sums, sq, hist = _data.rgb(np.asarray(im))
            brightness += np.asarray(hist, dtype=np.uint64)
            for i in range(3):
                rgb[i] += sums[i]
                squares[i] += sq[i]
        dialogue = []
        if language:
            dialogue = turns(row, caption, prompt, answer, messages, issues)
            if not issues:
                complete += 1
            stats["turns"].add(len(dialogue))
            for role, content in dialogue:
                if content:
                    roles[role] += 1
                field = {"user": "prompt", "assistant": "answer", "caption": "caption"}.get(role)
                if field and content:
                    stats[field].add(len(content))
        mask_size = None
        ids = None
        counts = {}
        if mask:
            annotation, _, _ = load(row.get(mask), root, max_pixels, issues, "mask")
            if annotation is not None:
                mask_size = annotation.size
                ids, counts = check_mask(annotation, im, background, classes, issues)
                if ids is not None:
                    matched += 1
                    pixel_counts.update(counts)
                    occurrences.update(counts.keys())
            annotation = None
        problems.update(issues)
        if issues:
            flagged += 1
            if len(audit) < 100:
                audit.append(
                    {
                        "row": rows,
                        "id": row_id,
                        "issues": issues,
                        "mask_size": mask_size,
                        "image_size": im.size if im else None,
                    }
                )
        if previews:
            slot = rows - 1 if rows <= previews else rng.randrange(rows)
            if slot < previews:
                item = {
                    "id": row_id,
                    "row": rows,
                    "issues": issues,
                    "counts": counts,
                    "dialogue": [(role, s[:1500]) for role, s in dialogue[:12]],
                    "truncated": len(dialogue) > 12 or any(len(s) > 1500 for _, s in dialogue[:12]),
                }
                if im is not None:
                    original_size = im.size
                    uri, size = thumb(im, 900)
                    item["thumbnail"] = thumb(im, 170)[0]
                    item.update(
                        image=uri,
                        brightness=hist,
                        mask_size=mask_size,
                        width=original_size[0],
                        height=original_size[1],
                        mode=mode,
                        format=fmt,
                    )
                    if ids is not None:
                        item["mask"] = mask_thumb(ids, size)
                if slot < len(examples):
                    examples[slot] = item
                else:
                    examples.append(item)
        im = ids = None
    channels = []
    if pixels:
        for i, k in enumerate("RGB"):
            mean = rgb[i] / pixels
            channels.append({"name": k, "mean": mean, "std": max(0, squares[i] / pixels - mean**2) ** 0.5})
    data = {
        "schema": 1,
        "producer": "moladata/0.1.0",
        "kind": "vision",
        "name": dataset.name,
        "rows": rows,
        "images": {
            "readable": readable,
            "pixels": pixels,
            "formats": dict(formats),
            "modes": dict(modes),
            "orientation": dict(aspects),
            "width": stats["width"].result(),
            "height": stats["height"].result(),
            "channels": channels,
            "brightness": brightness.tolist(),
        },
        "quality": {"flagged": flagged, "counts": dict(problems), "examples": audit},
        "preview_rows": sorted(e["row"] for e in examples),
        "seed": seed,
    }
    if mask:
        total = sum(pixel_counts.values())
        ids_seen = set(pixel_counts) | classes.keys()
        data["masks"] = {
            "aligned": matched,
            "background": background,
            "pixels": total,
            "classes": [
                {
                    "id": k,
                    "name": classes.get(k, "Background" if k == background else f"Class {k}"),
                    "color": color(k),
                    "pixels": pixel_counts[k],
                    "images": occurrences[k],
                    "share": pixel_counts[k] / total if total else None,
                }
                for k in sorted(ids_seen)
            ],
        }
    if language:
        data["language"] = dict(
            complete=complete,
            roles=dict(roles),
            mode="caption" if caption else "messages" if messages else "qa",
            **{k: stats[k].result() for k in ("turns", "prompt", "answer", "caption")},
        )
    return VisionProfile(data, sorted(examples, key=lambda item: item["row"]))
