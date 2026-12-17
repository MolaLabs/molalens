"""Local attribution and attention views with bounded image sizes."""

import struct
import zlib
from base64 import b64encode

import numpy as np

from .components import fmt, pairs, segmented


def png(rgb):
    # Encode RGB(A) directly so the core viewer needs no image library.
    h, w, c = rgb.shape

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    header = struct.pack(">IIBBBBB", w, h, 8, 2 if c == 3 else 6, 0, 0, 0)
    lines = np.zeros((h, 1 + w * c), dtype=np.uint8)
    lines[:, 1:] = np.clip(rgb, 0, 255).reshape(h, -1)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(lines.tobytes(), 3))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + b64encode(data).decode("ascii")


def reduce_image(values, limit=640):
    step = (max(values.shape[:2]) + limit - 1) // limit
    if step == 1:
        return values
    for axis in (0, 1):
        n = values.shape[axis]
        ids = np.arange(0, n, step)
        shape = [1] * values.ndim
        shape[axis] = len(ids)
        values = np.add.reduceat(values, ids, axis=axis, dtype=float) / np.diff(np.append(ids, n)).reshape(
            shape
        )
    return values


def input_image(source):
    raw = np.moveaxis(source, 0, -1)
    if raw.shape[-1] != 3:
        raw = np.repeat(raw.mean(axis=-1, keepdims=True), 3, axis=-1)
    raw = np.nan_to_num(reduce_image(raw))
    if raw.min() < 0 or raw.max() > 1:
        raw = (raw - raw.min()) / (np.ptp(raw) or 1)
    return png(raw * 255)


def attribution(report, uid, inline):
    values = np.asarray(report.values)
    if values.ndim not in (2, 3) or not values.size:
        return ""
    a = values
    combine = ""
    if values.ndim == 3:
        grouped = report.details.get("method") in ("occlusion", "ablation")
        a = values.mean(0) if grouped else values.sum(0)
        if len(values) > 1:
            combine = " · channel mean" if grouped else " · channel sum"
    if not np.isfinite(a).all():
        return ""
    a = reduce_image(a)
    peak = float(np.abs(a).max())
    mag = np.abs(a) / (peak or 1)
    if a.min() < 0:
        rgb = np.where(a[..., None] < 0, [253, 155, 95], [84, 163, 255])
        legend = f'<span>−{fmt(peak)}</span><i class="signed"></i><span>+{fmt(peak)}</span>'
    else:
        stops = [[68, 67, 215], [192, 57, 162], [255, 104, 64], [255, 212, 80], [255, 250, 176]]
        rgb = np.stack([np.interp(mag, np.linspace(0, 1, len(stops)), v) for v in zip(*stops)], axis=-1)
        legend = f"<span>0</span><i></i><span>{fmt(peak)}</span>"
    rgba = png(np.dstack((rgb, 255 * np.sqrt(mag))))
    original = switch = opacity = ""
    if report.preview is not None and report.preview.shape[1:] == values.shape[-2:]:
        original = f'<img aria-label="Input" alt="Model input" src="{input_image(report.preview)}">'
        switch = segmented(uid, [("input", "Input"), ("overlay", "Overlay"), ("map", "Attribution")], 1)
        if not inline:
            opacity = (
                '<label class="opacity">Opacity<input type="range" min="0" max="100" value="80"></label>'
            )
    meta = {k: v for k, v in report.rows[0].items() if k != "signal"} if report.rows else {}
    note = "Scaled within this map" + combine
    if original:
        note += ". Input in model coordinates."
    if not peak:
        note = "Zero attribution across the entire map."
    return f"""<div class="workspace"><div><div class="controls">{switch}{opacity}</div>
        <div class="stage">{original}<img class="heat" src="{rgba}" alt="Attribution grid"></div>
        <div class="legend"><svg aria-hidden="true" width="12" height="12" viewBox="0 0 12 12"><circle cx="6" cy="6" r="4" fill="none" stroke="currentColor"/><path stroke="currentColor" d="M6 5v4M6 3v1"/></svg>
        <small>{note}</small><div>{legend}</div></div></div>
        <div class="side"><div class="heading">Explanation</div>{pairs(report.details)}
        <div class="sub">Attribution</div>{pairs(meta)}</div></div>"""


def token_strip(report, limit):
    if not report.rows or report.values is None:
        return ""
    key = "token" if "token" in report.rows[0] else "input"
    values = np.asarray(report.values).ravel()
    if len(values) != len(report.rows):
        return ""
    # effects() keeps values in input order and ranks rows by absolute value.
    order = np.argsort(-np.abs(values), kind="stable")
    names = {i: row[key] for i, row in zip(order, report.rows) if i < limit}
    scale = np.max(np.abs(values)) or 1
    tokens = []
    for i, val in enumerate(values[:limit]):
        color = "96,165,250" if val >= 0 else "251,146,88"
        name = names[i]
        if key == "input" and report.details.get("group") == "token":
            name = name.partition(" · ")[2] or name
        tokens.append(
            f'<span title="{fmt(name)} · {val:+.5g}" style="background:rgba({color},{0.05 + 0.48 * abs(val) / scale:.3f})">{fmt(name)}</span>'
        )
    return (
        '<div class="tokens">'
        + "".join(tokens)
        + '</div><div class="note">Input order · blue positive · orange negative · intensity shows relative magnitude</div>'
    )


def last_token(values):
    steps = max(1, (len(values) + 47) // 48)
    windows = [values[i : i + steps].mean() for i in range(0, len(values), steps)]
    peak = max(max(windows), 1e-12)
    bars = []
    for i, value in enumerate(windows):
        first = i * steps
        name = (
            f"Token {first}" if steps == 1 else f"Tokens {first}–{min(first + steps, len(values)) - 1} mean"
        )
        bars.append(f'<i title="{name} · {fmt(value)}" style="height:{100 * value / peak:.4f}%"></i>')
    return '<div class="hist last">' + "".join(bars) + "</div>"


def matrix(values, labels):
    peak = values.max() or 1
    head = "".join(f"<th>{fmt(v)}</th>" for v in labels)
    rows = []
    for i, row in enumerate(values):
        body = "".join(
            f'<td title="{fmt(labels[i])} → {fmt(labels[j])} · {fmt(v)}" style="background:rgba(96,165,250,{0.05 + 0.95 * v / peak:.4f})"></td>'
            for j, v in enumerate(row)
        )
        rows.append(f"<tr><td>{fmt(labels[i])}</td>{body}</tr>")
    return f'<div class="matrix"><table><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def attention(report, uid):
    data = np.asarray(report.values)
    if data.ndim not in (3, 4) or not data.size:
        return ""
    n = min(len(data), 12)
    slides = []
    for i in range(n):
        layer = data[i]
        if layer.ndim == 3:
            layer = layer.mean(0)
        a = reduce_image(layer, 256)
        if a.shape[0] == a.shape[1] and len(a) <= 20:
            labels = (
                report.preview
                if report.preview is not None and len(report.preview) == len(a)
                else range(len(a))
            )
            view = matrix(a, labels)
        else:
            rgb = np.array([28, 30, 37]) + np.clip(a / (a.max() or 1), 0, 1)[..., None] * [77, 147, 218]
            view = f'<img alt="Attention at layer {i}" src="{png(rgb)}">'
        slides.append(
            f'<label><input type="radio" name="{uid}layer" {"checked" if i == n - 1 else ""}>{report.details.get("layer", i)}</label>{view}'
        )
    msg = "Mean across heads" if data.ndim == 4 else "Attention rollout"
    if "head" in report.details:
        msg = f"Head {int(report.details['head'])}"
    note = f" · first {n} of {len(data)} layers" if n < len(data) else ""
    return f'<div class="attention"><span>Layer</span>{"".join(slides)}</div><div class="note">{msg} · query rows, key columns · scaled per layer{note}</div>'
