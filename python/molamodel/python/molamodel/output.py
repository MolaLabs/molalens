"""The same reports in standalone files, loopback viewers and notebooks."""

import numbers
from importlib.resources import files
from uuid import uuid4

import numpy as np

from . import architecture, hierarchy, insights, maps
from .components import facts, fmt, histogram, limit_note, title
from .style import CSS
from .theme import theme

TABS = {
    "Module tree": "Modules",
    "Self-attention": "Attention heads",
    "Deletion check": "Deletion check",
    "Feature contributions": "Contributions",
    "Permutation importance": "Importance",
    "Additivity check": "Additivity",
    "ONNX · declared graph": "Graph",
    "Context ablation": "Ablation",
    "Embedding attribution": "Integrated gradients",
}
METHODS = {
    "gradcam": "Grad-CAM",
    "gradcam++": "Grad-CAM++",
    "eigencam": "Eigen-CAM",
    "layercam": "LayerCAM",
    "scorecam": "Score-CAM",
    "guided_gradcam": "Guided Grad-CAM",
    "integrated_gradients": "Integrated gradients",
}


def tab_name(report):
    if report.title == "Attribution":
        method = report.details.get("method", "")
        return METHODS.get(method, title(method)) or report.title
    return TABS.get(report.title, report.title)


def deletion(report):
    row = report.rows[0]
    selected, random = row["selected_drop"], row["random_mean"]
    low = min(0, selected, random)
    span = max(0, selected, random) - low or 1
    lines = []
    for name, value, color in [("Top region", selected, "var(--blue)"), ("Random mean", random, "#999")]:
        start = 100 * (min(0, value) - low) / span
        lines.append(
            f'<div class="checkline"><span>{name}</span><div class="track running"><i style="left:{start:.3f}%;width:{abs(value) * 100 / span:.3f}%;background:{color}"></i></div><b class="num">{fmt(value)}</b></div>'
        )
    fraction = report.details["fraction"]
    controls = report.details["random_controls"]
    return (
        f'<div class="heading">Score decrease after replacing {fraction:.1%} of the input</div>'
        + '<div class="check">'
        + "".join(lines)
        + "</div>"
        + f'<div class="note">Highest absolute attribution compared with {controls} random masks of equal size. Random standard deviation {fmt(row["random_std"])}.</div>'
    )


def table(report, limit):
    rows = report.rows
    if not rows:
        return ""
    cols = list(dict.fromkeys(k for row in rows[:limit] for k in row if k != "signal"))
    numeric = {k for k in cols if any(isinstance(r.get(k), numbers.Real) for r in rows[:20])}
    effect = next(
        (k for k in ("contribution", "effect", "delta", "drop", "influence") if k in numeric), None
    )
    scale = max((abs(r[effect]) for r in rows if r.get(effect) is not None), default=1) or 1
    waterfall = (
        effect == "contribution"
        and len(rows) <= limit
        and "baseline" in report.details
        and report.details.get("method") != "lime"
    )
    if waterfall:
        totals = np.cumsum([report.details["baseline"]] + [r[effect] for r in rows])
        offsets = (totals - totals.min()) * 100 / (np.ptp(totals) or 1)
    if report.title == "Weights":
        order = [
            "tensor",
            "shape",
            "distribution",
            "mean",
            "std",
            "min",
            "max",
            "zero_pct",
            "nan",
            "inf",
            "dtype",
            "finite",
            "l2",
        ]
        cols = [k for k in order if k in cols] + [k for k in cols if k not in order]
    heads = "".join(f'<th class="{"num" if k in numeric else ""}">{fmt(title(k))}</th>' for k in cols)
    if waterfall:
        heads += '<th>Running score</th><th class="num">After feature</th>'
    elif effect:
        heads += "<th>Direction</th>"
    body = []
    for i, r in enumerate(rows[:limit]):
        cells = []
        for k in cols:
            v = r.get(k)
            cls = "num" if k in numeric else ""
            label = fmt(v)
            if k == "parents" and report.title == "Graph":
                label = ", ".join(fmt(rows[j]["name"]) for j in v) or "—"
            if k in ("tensor", "feature", "module"):
                cls += " identifier"
            if k == effect and v is not None:
                cls += " pos" if v >= 0 else " neg"
                label = f"{v:+.5g}"
            elif k == "last_token" and report.title in ("Self-attention", "Attention rollout"):
                layer = report.values[i]
                last = layer[..., -1, :]
                if last.ndim == 2:
                    last = last.mean(0)
                label = maps.last_token(last)
            elif k == "distribution" and report.title == "Weights":
                label = histogram(report.values.get(r["tensor"], {}), compact=True) or label
            elif k in ("nan", "inf", "invalid") and v:
                cls += " neg"
            hint = f' title="{fmt(v)}"' if "identifier" in cls else ""
            cells.append(f'<td class="{cls}"{hint}>{label}</td>')
        if effect:
            val = r.get(effect) or 0
            color = "var(--blue)" if val >= 0 else "#fb9d63"
            if waterfall:
                start, end = sorted(offsets[i : i + 2])
                cells.append(
                    f'<td><div class="track running"><i style="left:{start:.3f}%;width:{end - start:.3f}%;background:{color}"></i></div></td><td class="num">{fmt(totals[i + 1])}</td>'
                )
            else:
                side = "left" if val >= 0 else "right"
                cells.append(
                    f'<td><div class="track"><i style="{side}:50%;width:{abs(val) * 50 / scale:.3f}%;background:{color}"></i></div></td>'
                )
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="sheet"><table><thead><tr>'
        + heads
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
        + limit_note(len(rows), limit)
    )


def fragment(report, uid, weights, inline):
    limit = 80 if inline else 500
    name = report.title
    if name == "Module tree" and "framework" not in report.details:
        return architecture.modules(report.rows, limit)
    if name in ("Graph", "ONNX · declared graph") and "framework" not in report.details:
        nodes = report.rows if name == "Graph" else report.values
        if nodes and len(nodes) > min(limit, 200):
            return hierarchy.render(nodes, uid, weights, inline)
        if nodes:
            body = architecture.graph(nodes, uid, weights, inline)
            if name != "Graph":
                body += "<details><summary>Operators</summary>" + table(report, limit) + "</details>"
            return body
        return table(report, limit)
    if name in ("Point cloud", "Video", "Audio") and report.preview is not None:
        panel = insights.media(report, inline)
        return panel + table(report, limit) if inline else panel
    if name == "Attribution" and report.values is not None:
        grid = maps.attribution(report, uid, inline)
        if grid:
            return grid
    if name == "Self-attention" and not inline:
        browser = insights.attention(report)
        if browser:
            return browser
    body = facts({k: v for k, v in report.details.items() if k != "model"})
    if name in ("Embedding attribution", "Context ablation"):
        body += maps.token_strip(report, limit)
    if name in ("Self-attention", "Attention rollout"):
        body += maps.attention(report, uid)
    if name == "Deletion check" and "fraction" in report.details:
        return deletion(report)
    return body + table(report, limit)


def render(reports, inline=False):
    if not reports:
        raise ValueError("Pass at least one report")
    first = reports[0]
    uid = "mm" + uuid4().hex
    weights = next((r.values for r in reports if r.title == "Weights"), None) or {}
    heading = first.details.get("model", first.title)
    if first.title == "Attribution" and len(reports) == 1:
        heading = tab_name(first)
    intro = ""
    if first.title in ("Graph", "ONNX · declared graph", "Module tree"):
        info = {k: v for k, v in first.details.items() if k != "model"}
        if first.title == "Graph" and first.details.get("source") == "torch.export":
            info["nodes"] = len(first.rows)
        else:
            info["modules" if first.title == "Module tree" else "operations"] = len(first.rows)
        intro = facts(info)
    if first.title == "Self-attention":
        intro = facts(
            {k: v for k, v in first.details.items() if k not in ("model", "example", "interpretation")}
        )
    if first.title in ("Point cloud", "Video", "Audio") and first.preview is not None and not inline:
        intro = facts(
            {
                k: v
                for k, v in first.details.items()
                if k in ("points", "frames", "samples", "voxel_size", "sample_rate", "fps", "data")
            }
        )
    tabs = []
    pages = []
    rules = []
    for i, r in enumerate(reports):
        key = uid + "r" + str(i)
        tabs.append(
            f'<label><input id="{key}" name="{uid}tabs" type="radio" {"checked" if not i else ""}>{fmt(tab_name(r))}</label>'
        )
        rules.append(f".mm:has(#{key}:checked) .page{i}{{display:block}}")
        pages.append(f'<div class="page page{i}">{fragment(r, key, weights, inline)}</div>')
    nav = '<div class="tabs">' + "".join(tabs) + "</div>" if len(tabs) > 1 else ""
    if not nav:
        rules = [f"#{uid} .page0{{display:block}}"]
    return f"""<style>{theme()}{CSS}{"".join(rules)}</style>
    <div class="mola-report mm {"mola-inline" if inline else ""}" id="{uid}">
    <div class="m-title">{fmt(heading)}</div>{intro}{nav}{"".join(pages)}</div>"""


def inline(*reports):
    return render(reports, inline=True)


SCRIPT = (
    architecture.SCRIPT
    + """
for(const input of document.querySelectorAll('.mm .opacity input')){
  input.oninput=()=>input.closest('.workspace').style.setProperty('--alpha',input.value/100);
}
"""
)


def html(*reports):
    """Combine reports as tabs. Example: Path("report.html").write_text(html(m.graph(), m.weights()))."""
    body = render(reports)
    parts = []
    if 'class="graph"' in body or 'class="opacity"' in body:
        parts.append(SCRIPT)
    for marker, resource in [("hierarchy", "hierarchy.js"), ("insight ", "insights.js")]:
        if f'class="{marker}' in body:
            parts.append(files("molamodel").joinpath(resource).read_text(encoding="utf-8"))
    script = '<script type="module">' + "\n".join(parts) + "</script>" if parts else ""
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{fmt(reports[0].details.get('model', reports[0].title))} · MolaModel</title>"
        f'<body style="background:#1c1c1c;margin:0">{body}{script}</body></html>'
    )
