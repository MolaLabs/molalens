"""Small HTML primitives for standalone and embedded reports."""

from html import escape

from .report import _fmt


def fmt(value):
    return escape(_fmt(value))


def title(key):
    return {
        "fps": "FPS",
        "sample_rate": "Sample rate (Hz)",
        "std": "Std. dev.",
        "mean_abs": "Mean absolute",
        "zero_pct": "Zeros (%)",
        "dtype": "Data type",
        "nan": "NaN",
        "inf": "Inf",
        "l2": "L2",
        "weight_bytes": "Weight bytes",
    }.get(key, key.replace("_", " ").capitalize())


def facts(data):
    return (
        '<div class="m-facts">'
        + "".join(f"<span>{fmt(title(k))}<b>{fmt(v)}</b></span>" for k, v in data.items())
        + "</div>"
    )


def pairs(data):
    return (
        '<div class="pairs">'
        + "".join(f"<span>{fmt(title(k))}</span><b>{fmt(v)}</b>" for k, v in data.items() if v is not None)
        + "</div>"
    )


def segmented(uid, options, selected=0):
    return (
        '<div class="switch">'
        + "".join(
            f'<label><input type="radio" name="{uid}" class="{key}" {"checked" if i == selected else ""}>{fmt(label)}</label>'
            for i, (key, label) in enumerate(options)
        )
        + "</div>"
    )


def limit_note(n, limit):
    if n <= limit:
        return ""
    return f'<div class="note">Showing {limit:,} of {n:,} rows. Export JSON for all rows.</div>'


def histogram(info, compact=False):
    if "counts" not in info:
        return ""
    counts, edges = info["counts"], info["edges"]
    import numpy as np

    step = max(1, (len(counts) + 47) // 48)
    vals = np.add.reduceat(counts, np.arange(0, len(counts), step))
    peak = max(vals.max(), 1)
    bars = "".join(
        f'<i style="height:{100 * n / peak:.3f}%" title="{fmt(edges[i * step])} to {fmt(edges[min((i + 1) * step, len(counts))])} · {int(n):,} values"></i>'
        for i, n in enumerate(vals)
    )
    axis = (
        ""
        if compact
        else f'<div class="axis"><span>{fmt(edges[0])}</span><span>{fmt(edges[-1])}</span></div>'
    )
    return f'<div class="hist">{bars}</div>{axis}'
