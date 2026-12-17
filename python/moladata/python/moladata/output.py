"""Self-contained HTML with native disclosure controls."""

from html import escape

from .report import count, fmt, label_rows, rate
from .theme import theme

CSS = """
.md-root{--edge:var(--line)}
.md-root .md-sub{color:var(--muted);font-size:11px}
.md-root .md-target,.md-root .md-cols{border:1px solid var(--edge);background:var(--bg);border-radius:8px;overflow:hidden}
.md-root .md-target{display:grid;grid-template-columns:minmax(150px,1fr) 2fr;margin:0 0 16px}
.md-root .md-metric{padding:12px 16px;border-right:1px solid var(--edge);font-size:12px;align-self:center}
.md-root .md-metric strong{display:block;color:white;font-size:18px;line-height:20px;font-weight:600;margin:2px 0}
.md-root .md-breakdown{padding:12px 16px;min-width:0;align-self:center;max-height:250px;overflow:auto}
.md-root .md-share{display:grid;grid-template-columns:minmax(65px,1fr) 2fr 70px minmax(105px,1fr);align-items:center;gap:12px;font-size:13px;margin:9px 0;text-align:right}
.md-root .md-share span:first-child{text-align:left;overflow-wrap:anywhere}
.md-root .md-rail{height:7px;border-radius:3px;background:#353535;overflow:hidden}
.md-root .md-rail i{background:var(--blue);height:100%;display:block;border-radius:3px}
.md-root .md-row{display:grid;grid-template-columns:1.45fr .8fr .78fr .9fr .9fr .9fr 1.45fr;gap:14px;align-items:center;padding:6px 12px;text-align:right}
.md-root summary.md-row{cursor:pointer;list-style:none;font:12px/18px var(--family)}
.md-root summary::-webkit-details-marker{display:none}
.md-root .md-row>span{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.md-root .md-row span:first-child,.md-root .md-row span:nth-child(2){text-align:left}
.md-root .md-row span:first-child{font-family:var(--family)}
.md-root .md-row span:nth-child(2){font:12px/18px var(--family);color:var(--muted)}
.md-root .md-head{font-size:11px;background:var(--panel);color:#d4d4d4;padding-block:7px}
.md-root details{border-top:1px solid var(--edge)}
.md-root details[open] summary,.md-root summary:hover{background:#242424}
.md-root summary:focus-visible{outline:2px solid var(--blue);outline-offset:-3px}
.md-root summary span:first-child:before{content:"›";display:inline-block;width:16px;color:var(--muted);font-size:17px;line-height:1}
.md-root details[open] summary span:first-child:before{content:"⌄";color:var(--blue)}
.md-root .md-chart{display:flex;align-items:end;justify-content:end;gap:2px;height:20px}
.md-root .md-chart i{display:block;flex:1;max-width:26px;background:#60a5fa;border-radius:1.5px 1.5px 0 0}
.md-root .md-content{padding:18px 24px;background:#202020;overflow-wrap:anywhere}
.md-root .md-content .md-chart{height:105px;justify-content:start;margin-top:14px;gap:3px}
.md-root .md-content .md-chart i{max-width:none}
.md-root .md-chart i:hover{background:#c9dfff}
.md-root .md-stats{display:flex;flex-wrap:wrap;gap:18px 32px;margin:0 0 14px}
.md-root .md-stats b{display:block;font:13px/20px var(--family)}
.md-root .md-axis{display:flex;justify-content:space-between;margin:5px 0 0}
.md-root .md-tags{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.md-root .md-tags span{padding:4px 10px;background:#303030;border-radius:5px;font-size:13px}
.md-root .md-tags b{color:var(--blue);margin-left:8px;font-weight:500}
.md-root .md-foot{font-size:11px;margin:10px 0 0;color:var(--muted)}
.md-root .md-warn{color:var(--warn)}
@container(max-width:850px){
.md-root .md-target{grid-template-columns:1fr}
.md-root .md-metric{border:0;border-bottom:1px solid var(--edge)}
.md-root .md-row{grid-template-columns:1.7fr .8fr .75fr .9fr 1fr;padding:12px;gap:9px}
.md-root .md-row span:nth-child(5),.md-root .md-row span:nth-child(6){display:none}}
@container(max-width:540px){
.md-root .md-row{grid-template-columns:1.5fr .72fr 1fr}
.md-root .md-row span:nth-child(2),.md-root .md-row span:nth-child(4){display:none}
.md-root .md-share{grid-template-columns:1fr 62px 1fr;gap:6px}
.md-root .md-rail{display:none}
.md-root .md-breakdown,.md-root .md-metric{padding:14px}}
"""


def esc(value):
    return escape(fmt(value), quote=True)


def balance(data):
    lab = data["labels"]
    if lab is None:
        return ""
    selected = "positive" in lab
    title = esc(data["target"])
    if selected:
        title += f" = {esc(lab['positive'])}"
        big = rate(lab["rate"])
        small = f"{lab['positives']:,} of {lab['labeled']:,} labeled rows"
    else:
        big = f"{len(lab['counts']):,} classes"
        small = f"{lab['labeled']:,} labeled rows"
    rows = list(label_rows(data))
    peak = max((r["rate"] or 0 for _, r in rows), default=0) or 1
    items = []
    for key, r in rows:
        width = 100 * (r["rate"] or 0) / peak
        items.append(
            f'<div class="md-share"><span>{esc(key)}</span><div class="md-rail"><i style="width:{width:.3f}%"></i></div><span>{rate(r["rate"])}</span><span class="md-sub">{r["positives"]:,} / {r["labeled"]:,}</span></div>'
        )
    if not selected:
        for split in data["splits"]:
            name = "(missing split)" if split["name"] is None else esc(split["name"])
            tags = "".join(f"<span>{esc(v['value'])}<b>{v['count']:,}</b></span>" for v in split["counts"])
            items.append(
                f'<details><summary style="cursor:pointer;padding:8px 0">{name} · {split["labeled"]:,} labeled · {split["missing"]:,} missing · {split["invalid"]:,} invalid</summary><div class="md-tags">{tags}</div></details>'
            )
    heading = "Positive rate" if selected else "Class share"
    if selected and data["split"] is not None:
        heading += f" by {esc(data['split'])}"
    scale = f" · bars relative to {rate(peak)}" if any(r["rate"] for _, r in rows) else ""
    return f"""<section class="md-target"><div class="md-metric">{title}<strong>{big}</strong>
    <div>{small}</div><div class="md-sub">{lab["missing"]:,} missing labels · {lab["invalid"]:,} invalid</div></div>
    <div class="md-breakdown"><div class="md-sub">{heading}{scale}</div>{"".join(items)}</div></section>"""


def bars(f, large=False):
    if f.get("top") and not large:
        values = [(esc(r["value"]), r["count"]) for r in f["top"]]
    elif "distribution" in f:
        d = f["distribution"]
        edges = d["edges"]
        values = [(f"{esc(edges[i])} – {esc(edges[i + 1])}", v) for i, v in enumerate(d["counts"])]
    else:
        return "—"
    peak = max(v for _, v in values) or 1
    chart = "".join(
        f'<i title="{name} · {v:,}" style="height:{max(1, v / peak * 100) if v else 0:.2f}%"></i>'
        for name, v in values
    )
    return '<span class="md-chart">' + chart + "</span>"


def column(name, f):
    cls = "md-warn" if f["missing"] else "md-sub"
    stats = ["min", "p05", "p25", "median", "p75", "p95", "max", "zeros", "infinite", "distinct"]
    numbers = "".join(
        f'<div><span class="md-sub">{k.capitalize()}</span><b>{esc(f[k])}</b></div>'
        for k in stats
        if k in f
    )
    more = f'<div class="md-stats"><div><span class="md-sub">Data type</span><b>{esc(f["type"])}</b></div>{numbers}</div>'
    if "precision" in f:
        more += f'<p class="md-warn">{esc(f["precision"])}</p>'
    if "distribution" in f:
        d = f["distribution"]
        method = "Uniform sample" if d["method"] == "sample" else "Full scan"
        units = "Length in characters" if f["kind"] == "text" else "Values"
        more += f'<div class="md-sub">{units} · {method} · {d["observations"]:,} of {f["finite"]:,} finite values for bins and quantiles</div>'
        more += (
            bars(f, True)
            + f'<div class="md-axis md-sub"><span>{esc(d["edges"][0])}</span><span>{esc(d["edges"][-1])}</span></div>'
        )
    if f.get("top"):
        tags = "".join(f"<span>{esc(v['value'])}<b>{v['count']:,}</b></span>" for v in f["top"])
        more += f'<div class="md-tags">{tags}</div>'
    elif "distinct" in f and f["distinct"] is None:
        more += '<p class="md-sub">Category listing omitted due to size limits.</p>'
    summary = f'<span title="{esc(name)}">{esc(name)}</span><span>{esc(f["kind"])}</span><span class="{cls}">{f["missing"]:,}</span>'
    summary += "".join(f"<span>{esc(f.get(k))}</span>" for k in ("mean", "std", "median"))
    return f'<details><summary class="md-row">{summary}{bars(f)}</summary><div class="md-content">{more}</div></details>'


def fragment(data, *, inline=True):
    cols = data["columns"]
    missing = sum(f["missing"] for f in cols.values())
    infinite = sum(f["infinite"] for f in cols.values())
    sampled = sum(f.get("distribution", {}).get("method") == "sample" for f in cols.values())
    headers = "".join(
        f"<span>{name}</span>"
        for name in ["Column", "Type", "Missing", "Mean", "Std dev", "Median", "Distribution"]
    )
    note = (
        f"Quantiles and histograms use up to {data['sample_size']:,} values per column. {sampled} sampled."
        if sampled
        else "All distributions use the full scan."
    )
    facts = "".join(
        f"<span>{name}<b>{fmt(n)}</b></span>"
        for name, n in (("Columns", len(cols)), ("Missing cells", missing), ("Infinite values", infinite))
        if n or name == "Columns"
    )
    return f"""<style>{theme()}{CSS}</style><main class="mola-report md-root {"mola-inline" if inline else ""}">
    <div class="m-title">{esc(data["name"])}<small>{count(data["rows"], "row")}</small></div>
    <div class="m-facts">{facts}</div>
    {balance(data)}
    <section class="md-cols"><div class="md-row md-head">{headers}</div>{"".join(column(k, f) for k, f in cols.items())}</section>
    <div class="md-foot">Counts, means and standard deviations use the full scan. {note}<br>Text statistics use character lengths. Category bars show up to ten most frequent values.</div></main>"""


def page(data):
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{esc(data["name"])} · MolaData</title></head><body style="background:#1c1c1c;margin:0">{fragment(data, inline=False)}</body></html>'
