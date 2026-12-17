"""The same local report as an HTML file, notebook cell or loopback page."""

from html import escape
from uuid import uuid4

from .report import count, fmt, rate
from .theme import theme
from .vision_report import measures
from .vision_style import CSS


def esc(value):
    return escape(str(value), quote=True)


def fact(label, value):
    return f"<span>{esc(label)}<b>{esc(value)}</b></span>"


def table(head, rows):
    headers = "".join(f"<th>{esc(k)}</th>" for k in head)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table"><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'


def brightness(values):
    peak = max(values) or 1
    bars = "".join(
        f'<i title="{8 * i}–{8 * i + 7} · {v:,} pixels" style="height:{v * 100 / peak:.2f}%"></i>'
        for i, v in enumerate(values)
    )
    return f'<div class="hist">{bars}</div><div class="axis"><span>Dark</span><span>Light</span></div>'


def statistics(p):
    im = p.images
    facts = [fact("Images", f"{im['readable']:,} / {p.rows:,}")]
    if p.masks:
        facts.append(fact("Aligned masks", f"{p.masks['aligned']:,} / {p.rows:,}"))
    if p.language:
        facts.append(fact("Complete pairs", f"{p.language['complete']:,} / {p.rows:,}"))
    facts.append(fact("Pixels", fmt(im["pixels"])))
    yield f'<div class="m-facts">{"".join(facts)}</div>'
    fields = [(title, d) for title, d in measures(p) if d["count"]]
    if fields:
        yield table(
            ["Field", "Count", "Min", "Mean", "Median", "Max"],
            (
                [esc(title)] + [fmt(d[k]) for k in ("count", "min", "mean", "median", "max")]
                for title, d in fields
            ),
        )
        if any(d["median_sample"] < d["count"] for _, d in fields):
            yield '<p class="foot">Medians use sampled values.</p>'
    if p.masks:
        m = p.masks
        yield f'<div class="subtitle">Segmentation<small>{m["pixels"]:,} pixels in aligned masks</small></div>'
        rows = []
        for c in sorted(m["classes"], key=lambda v: -v["pixels"])[:128]:
            key = f'<i class="dot" style="background:{c["color"]}"></i>{esc(c["name"])}'
            bar = f'<span class="value"><i style="width:{(c["share"] or 0) * 100:.3f}%"></i></span>'
            rows.append([key, fmt(c["images"]), fmt(c["pixels"]), rate(c["share"]) + bar])
        yield table(["Class", "Images", "Pixels", "Share"], rows)
        if len(m["classes"]) > 128:
            yield '<p class="foot">Showing 128 classes by pixel count. Export JSON for all classes.</p>'
    if im["pixels"]:
        yield '<div class="subtitle">Images</div>'
        info = [
            fact(k.capitalize(), ", ".join(f"{key} ({n:,})" for key, n in im[k].items()))
            for k in ("formats", "modes", "orientation")
        ]
        info.append(fact("Mean RGB", " / ".join(f"{v['mean']:.1f}" for v in im["channels"])))
        yield f'<div class="m-facts">{"".join(info)}</div>'
        yield '<div class="subtitle">Brightness</div>' + brightness(im["brightness"])
    if p.language:
        roles = "".join(fact(k.capitalize(), fmt(n)) for k, n in p.language["roles"].items())
        yield f'<div class="subtitle">Messages</div><div class="m-facts">{roles}</div>'


def coverage(classes, e):
    if not e["counts"]:
        return ""
    total = sum(e["counts"].values())
    parts = []
    for k, n in sorted(e["counts"].items(), key=lambda v: -v[1])[:128]:
        c = classes[k]
        parts.append(
            f'<span class="part"><i class="dot" style="background:{c["color"]}"></i>{esc(c["name"])}<small>{rate(n / total)}</small></span>'
        )
    return (
        '<details><summary>Pixel coverage</summary><div class="parts">'
        + "".join(parts)
        + "</div></details>"
    )


def dialogue(e):
    if not e["dialogue"]:
        return ""
    messages = []
    for role, content in e["dialogue"]:
        title = {"assistant": "Answer", "user": "Prompt"}.get(role, role.capitalize())
        messages.append(f"<div><small>{esc(title)}</small><p>{esc(content) or '—'}</p></div>")
    if e["truncated"]:
        messages.append("<small>Preview truncated</small>")
    return '<div class="dialogue">' + "".join(messages) + "</div>"


def example(p, e, classes):
    img = "<small>Image unavailable</small>"
    facts = mask = detail = warning = ""
    if "image" in e:
        img = f'<img src="{e["image"]}" alt="Preview of {esc(e["id"])}">'
        facts = f"{e['width']:,} × {e['height']:,} · {esc(e['mode'])}"
        if e["format"] != "memory":
            facts += f" · {esc(e['format'])}"
        if "mask" in e:
            mask = f'<img class="labels" src="{e["mask"]}" alt="Class map">'
            detail = coverage(classes, e)
        elif p.masks:
            mask = '<span class="missing">Mask unavailable · showing the original</span>'
            if e["mask_size"]:
                w, h = e["mask_size"]
                facts += f" · Mask {w:,} × {h:,}"
        else:
            detail = (
                "<details"
                + ("" if p.language else " open")
                + "><summary>Brightness</summary>"
                + brightness(e["brightness"])
                + "</details>"
            )
    if e["issues"]:
        warning = '<div class="issue">' + " · ".join(esc(s.capitalize()) for s in e["issues"]) + "</div>"
    ratio = e.get("width", 16) / e.get("height", 9)
    return f"""<div class="workspace"><div class="canvas">
    <figure class="stage" style="--ratio:{ratio}">{img}{mask}</figure></div>
    <div class="meta"><div class="name">{esc(e["id"])}</div><div class="facts">{facts}</div>
    {warning}{dialogue(e)}{detail}</div></div>"""


def gallery(p, uid, examples, inline):
    n = len(examples)
    classes = {c["id"]: c for c in p.masks["classes"]} if p.masks else {}
    modes = ""
    if any("mask" in e for e in examples):
        choices = "".join(
            f'<label><input type="radio" class="{k}" name="{uid}mode" {"checked" if k == "raw" else ""}>{name}</label>'
            for k, name in [("raw", "Original"), ("blend", "Overlay"), ("only", "Mask")]
        )
        fade = (
            ""
            if inline
            else '<label class="fade">Opacity<input type="range" min="0" max="100" value="52"></label>'
        )
        modes = f'<div class="actions"><div class="views">{choices}</div>{fade}</div>'
    nav = []
    slides = []
    tiles = []
    rules = []
    for i, e in enumerate(examples):
        key = uid + str(i)
        selected = f".mv:has(#{key}:checked)"
        if n > 1:
            nav.append(
                f'<div class="steps s{i}"><label aria-label="Previous example" title="Previous" for="{uid}{(i - 1) % n}"></label><span>{i + 1} / {n}</span><label aria-label="Next example" title="Next" for="{uid}{(i + 1) % n}"></label></div>'
            )
            rules.append(f"{selected} .s{i}{{display:flex}}")
        slides.append(
            f'<input type="radio" class="pick" name="{uid}pick" id="{key}" aria-label="Example {i + 1}" {"checked" if i == 0 else ""}><section class="slide">{example(p, e, classes)}</section>'
        )
        if not inline and n > 1:
            thumbnail = f'<img src="{e.get("thumbnail", e["image"])}" alt="">' if "image" in e else "—"
            tiles.append(
                f'<label class="tile" title="{esc(e["id"])}" for="{key}">{thumbnail}{"<i></i>" if e["issues"] else ""}</label>'
            )
            rules.append(f'{selected} .tile[for="{key}"]{{opacity:1;box-shadow:0 0 0 2px var(--blue)}}')
    toolbar = f'<div class="toolbar">{modes or "<span></span>"}{"".join(nav)}</div>' if modes or nav else ""
    film = f'<div class="film">{"".join(tiles)}</div>' if tiles else ""
    return f"<style>{''.join(rules)}</style>{toolbar}{''.join(slides)}{film}"


def issues(p, examples, inline):
    slots = {e["row"]: i for i, e in enumerate(examples)}
    rows = []
    for e in p.quality["examples"]:
        reasons = " · ".join(s.capitalize() for s in e["issues"])
        if "size mismatch" in e["issues"]:
            w, h = e["image_size"]
            mw, mh = e["mask_size"]
            reasons += f" · {w} × {h} vs {mw} × {mh}"
        title = esc(e["id"])
        if e["row"] in slots and not inline:
            title = f'<button class="jump" data-slide="{slots[e["row"]]}">{title}</button>'
        rows.append([title, fmt(e["row"]), esc(reasons)])
    body = table(["Example", "Row", "Issue"], rows)
    if len(rows) < p.quality["flagged"]:
        body += '<p class="foot">Showing the first 100 flagged records.</p>'
    return body


SCRIPT = """
const panel=document.currentScript.parentElement;
const picks=panel.querySelectorAll('.pick');
function pick(i){
  picks[i].checked=true;
  const tile=panel.querySelector('.tile[for="'+picks[i].id+'"]');
  if(tile){
    const film=tile.parentElement, a=tile.getBoundingClientRect(),b=film.getBoundingClientRect();
    if(a.right>b.right||a.left<b.left) film.scrollLeft+=a.left-b.left-(b.width-a.width)/2;
  }
}
panel.addEventListener('input',e=>{
  if(e.target.type==='range') panel.style.setProperty('--opacity',e.target.value/100);
  if(e.target.matches('.pick')) pick([...picks].indexOf(e.target));
});
panel.addEventListener('click',e=>{
  if(!e.target.matches('.jump')) return;
  const tab=panel.querySelector('.examples');
  tab.checked=true;
  pick(Number(e.target.dataset.slide));
  tab.focus({preventScroll:true});
  panel.scrollIntoView({block:'start'});
});
document.addEventListener('keydown',e=>{
  if(!panel.querySelector('.examples:checked') || picks.length<2 || e.altKey || e.ctrlKey || e.metaKey || e.target.matches('input:not(.pick),button')) return;
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
    e.preventDefault();
    const i=[...picks].findIndex(x=>x.checked);
    pick((i+(e.key==='ArrowRight'?1:-1)+picks.length)%picks.length);
  }
});
"""


def render(p, *, inline=False, start=0, limit=None):
    uid = "mv" + uuid4().hex
    examples = p.examples[start : start + limit if limit is not None else None]
    sections = []
    if examples:
        sections.append(
            ("examples", "Examples", len(examples), "gallery", gallery(p, uid, examples, inline))
        )
    sections.append(("stats", "Statistics", None, "summary", "".join(statistics(p))))
    if p.quality["flagged"]:
        sections.append(("issues", "Issues", p.quality["flagged"], "audit", issues(p, examples, inline)))
    tabs = []
    pages = []
    for i, (key, title, n, classname, content) in enumerate(sections):
        extra = f"<small>{n:,}</small>" if n is not None else ""
        tabs.append(
            f'<label class="tab"><input type="radio" name="{uid}section" class="{key}" {"checked" if i == 0 else ""}>{title}{extra}</label>'
        )
        pages.append(f'<div class="page {classname}">{content}</div>')
    script = "" if inline else f"<script>(()=>{{{SCRIPT}}})();</script>"
    return f"""<style>{theme()}{CSS}</style><div class="mola-report mv {"mola-inline" if inline else ""}" id="{uid}">
    <div class="m-title">{esc(p.data["name"])}<small>{count(p.rows, "record")}</small></div>
    <div class="tabs">{"".join(tabs)}</div>{"".join(pages)}{script}</div>"""
