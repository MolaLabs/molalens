"""Render module ownership and directed operation graphs."""

from collections import defaultdict

from .components import fmt, histogram, limit_note, pairs


def modules(rows, limit):
    children = defaultdict(list)
    for i, row in enumerate(rows[1:limit], 1):
        parent = row["module"].rpartition(".")[0] or "(root)"
        children[parent].append(i)

    def branch(i, depth):
        row = rows[i]
        path = row["module"]
        nested = [branch(j, depth + 1) for j in children[path]]
        size = row["direct_parameters"] + sum(n for n, _ in nested)
        name = path.split(".")[-1] if i else row["type"]
        kind = fmt(row["type"]) if i else ""
        line = f'<span title="{fmt(path)}">{fmt(name)}</span><small>{kind}</small><span class="num">{size:,}</span>'
        if row["shapes"]:
            line += f'<span class="shapes">{fmt(row["shapes"])}</span>'
        indent = min(depth, 12) * 16
        if nested:
            html = f'<details {"open" if depth < 2 else ""}><summary style="--indent:{indent}px">{line}</summary>{"".join(body for _, body in nested)}</details>'
        else:
            html = f'<div class="leaf" style="--indent:{indent}px">{line}</div>'
        return size, html

    if not rows:
        return ""
    return (
        limit_note(len(rows), limit)
        + '<div class="tree"><div class="leaf head"><span>Module</span><small>Type</small><span class="num">Parameters</span><span class="shapes">Shapes</span></div>'
        + branch(0, 0)[1]
        + '</div><div class="note">Declared modules · counts include displayed children. Shared parameters can appear in more than one module.</div>'
    )


def glyph(op):
    name = op.lower()
    if name in ("input", "output"):
        color, path = "#bdbdbd", "M3 9h12m-5-5 5 5-5 5"
    elif "conv" in name or "linear" in name or name == "gemm":
        color, path = "#82b5ff", "M3 3h12v12H3zM7 3v12M11 3v12M3 7h12M3 11h12"
    elif "pool" in name or "flatten" in name or "reshape" in name:
        color, path = "#b6a0fa", "M2 5l7-3 7 3-7 3zM2 9l7 3 7-3M2 13l7 3 7-3"
    elif name in ("add", "cat", "concat", "mul"):
        color, path = "#f4b77a", "M9 3v12M3 9h12" if name == "add" else "M3 3v2q0 4 6 4t6-4V3M9 9v6"
    else:
        color, path = "#67d2b0", "M2 14h5L15 4"
    return f'<svg viewBox="0 0 18 18" width="17" height="17" aria-hidden="true"><path d="{path}" stroke="{color}" fill="none" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/></svg>'


def inspector(i, nodes, children, weights, uid):
    node = nodes[i]
    body = f'<div class="heading">{fmt(node["operator"])}</div><div class="muted">{fmt(node["name"])}</div>'
    props = {k: v for k, v in node.items() if k not in ("name", "operator", "parents", "tensors")}
    if props:
        body += pairs(props)
    tensors = node.get("tensors", {})
    if tensors:
        body += '<div class="sub">Tensors</div>'
        for name, shape in tensors.items():
            body += f'<div class="tensor"><span title="{fmt(name)}">{fmt(name.split(".")[-1])}</span><small>{fmt(shape)}</small></div>'
            body += histogram(weights.get(name, {}))
    for label, links in [("Inputs", node["parents"]), ("Outputs", children[i])]:
        if links:
            body += f'<div class="sub">{label}</div>'
            for j in links:
                dest = nodes[j]
                body += f'<label class="link" for="{uid}n{j}">{fmt(dest["name"])}<small>{fmt(dest["operator"])}</small></label>'
    return body


def layout(nodes):
    # Graphs are topologically ordered. Long edges bypass intermediate rows.
    ranks = []
    levels = defaultdict(list)
    children = defaultdict(list)
    for i, node in enumerate(nodes):
        for j in node["parents"]:
            children[j].append(i)
        depth = max((ranks[j] + 1 for j in node["parents"]), default=0)
        levels[depth].append(i)
        ranks.append(depth)
    width = max(len(level) for level in levels.values()) * 198 + 50
    height = len(levels) * 84 + 12
    positions = {}
    for depth, level in levels.items():
        for col, i in enumerate(level):
            positions[i] = (width / 2 + (col - (len(level) - 1) / 2) * 198, 22 + 84 * depth)
    paths = []
    for i, node in enumerate(nodes):
        x, y = positions[i]
        for j in node["parents"]:
            a, b = positions[j]
            b += 52
            if ranks[i] - ranks[j] == 1:
                d = f"M{a} {b} C{a} {b + 16} {x} {y - 16} {x} {y - 3}"
            else:
                rail = width - 12 if a >= width / 2 else 12
                d = f"M{a} {b} Q{a} {b + 13} {a + (rail - a) * 0.5} {b + 13} H{rail} V{y - 14} H{x} V{y - 3}"
            paths.append(f'<path class="e{i} e{j}" d="{d}"/>')
    return width, height, positions, children, "".join(paths)


def graph(nodes, uid, weights, inline):
    width, height, positions, children, paths = layout(nodes)
    selected = next((i for i, n in enumerate(nodes) if n.get("tensors")), 0)
    boxes, panels, rules = [], [], []
    for i, node in enumerate(nodes):
        name, op = node["name"], node["operator"]
        kind = {"cat": "Concatenate", "flatten": "Flatten", "add": "Add"}.get(op, op)
        x, y = positions[i]
        key = f"{uid}n{i}"
        boxes.append(f"""<label class="node" style="left:{x - 88}px;top:{y}px" title="{fmt(name)} · {fmt(op)}">
            <input id="{key}" type="radio" name="{uid}op" {"checked" if i == selected else ""}>
            {glyph(op)}<span><b>{fmt(kind)}</b><small>{fmt(name)}</small></span></label>""")
        panels.append(f'<div class="inspect p{i}">{inspector(i, nodes, children, weights, uid)}</div>')
        rules.append(
            f".graph:has(#{key}:checked) .p{i}{{display:block}} .graph:has(#{key}:checked) .e{i}{{stroke:var(--blue)}}"
        )
    tools = (
        ""
        if inline
        else """<div class="tools"><input type="search" placeholder="Find a layer" aria-label="Find a layer"><small aria-live="polite"></small>
        <button type="button" aria-label="Zoom out">−</button><button type="button" aria-label="Reset zoom">100%</button><button type="button" aria-label="Zoom in">+</button></div>"""
    )
    return f"""<style>{"".join(rules)}</style><div class="graph"><div class="plot">{tools}
        <div class="scroll"><div class="plane" style="width:{width}px;height:{height}px">
        <svg class="edges" width="{width}" height="{height}" aria-hidden="true">
        <defs><marker id="{uid}tip" markerWidth="5" markerHeight="6" refX="3" refY="3" orient="auto"><path d="M0 0L5 3L0 6Z" fill="#888"/></marker></defs>
        <g marker-end="url(#{uid}tip)">{paths}</g></svg>{"".join(boxes)}</div></div></div>
        <div class="side">{"".join(panels)}</div></div>"""


SCRIPT = """
for (const graph of document.querySelectorAll('.mm .graph')) {
  const plane=graph.querySelector('.plane'), box=graph.querySelector('.scroll');
  const search=graph.querySelector('input[type=search]'), count=graph.querySelector('.tools small');
  const [less,reset,more]=graph.querySelectorAll('button');
  const nodes=[...graph.querySelectorAll('.node')];
  let zoom=1, index=0;
  function reveal(node) {
    node.querySelector('input').checked=true;
    const a=box.getBoundingClientRect(), b=node.getBoundingClientRect();
    box.scrollTop+=b.top-a.top+(b.height-a.height)/2;
    box.scrollLeft+=b.left-a.left+(b.width-a.width)/2;
    graph.querySelector('.side').scrollTop=0;
  }
  function resize(value) {
    zoom=Math.max(.4,Math.min(1.6,value));
    plane.style.zoom=zoom;
    reset.textContent=Math.round(zoom*100)+'%';
    reveal(plane.querySelector(':checked').closest('.node'));
  }
  less.onclick=()=>resize(zoom-.15);
  more.onclick=()=>resize(zoom+.15);
  reset.onclick=()=>resize(1);
  function find(next) {
    const term=search.value.trim().toLowerCase();
    const found=nodes.filter(n=>n.title.toLowerCase().includes(term));
    index=next?(index+1)%Math.max(1,found.length):0;
    count.textContent=term?(found.length?(index+1)+' / '+found.length:'No match'):'';
    if(term && found.length) reveal(found[index]);
  }
  search.oninput=()=>find(false);
  search.onkeydown=e=>{if(e.key==='Enter')find(true)};
  graph.onchange=e=>{
    if(e.target.type!=='radio')return;
    graph.querySelector('.side').scrollTop=0;
    if(e.target.matches(':focus-visible'))reveal(e.target.closest('.node'));
  };
  graph.querySelectorAll('.link').forEach(l=>l.onclick=e=>{
    e.preventDefault();reveal(l.control.closest('.node'));
  });
}
"""
