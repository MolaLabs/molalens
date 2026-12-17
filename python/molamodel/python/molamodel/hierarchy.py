"""Group adjacent operations by module without merging separate calls."""

import json
from itertools import groupby

from .components import fmt, histogram

WIDTH = 48


def scope(node):
    if node.get("module"):
        return node["module"].split(".")
    # ONNX commonly uses slash-separated module paths.
    return node["name"].strip("/").split("/")[:-1]


def build(nodes):
    paths = [scope(node) for node in nodes]
    groups = []
    size = len(nodes)

    def span(index):
        if index < size:
            return index, index + 1
        g = groups[index - size]
        return g["start"], g["end"]

    def group(name, path, children):
        first, last = span(children[0])[0], span(children[-1])[1]
        groups.append({"name": name, "path": path, "start": first, "end": last, "children": children})
        return size + len(groups) - 1

    def bundle(items):
        first, last = span(items[0])[0], span(items[-1])[1]
        return group(f"Operations {first + 1}–{last}", "", items)

    def bounded(items):
        while len(items) > WIDTH:
            items = [bundle(items[i : i + WIDTH]) for i in range(0, len(items), WIDTH)]
        return items

    def split(indices, depth):
        result = []
        for key, run in groupby(indices, lambda i: paths[i][depth] if depth < len(paths[i]) else None):
            members = list(run)
            if key is None:
                if len(members) >= 12 and len(members) < len(indices):
                    result.append(bundle(bounded(members)))
                else:
                    result.extend(members)
                continue
            if len(members) == 1:
                result.extend(members)
                continue
            path = ".".join(paths[members[0]][: depth + 1])
            kids = split(members, depth + 1)
            if len(kids) == 1 or (depth == 0 and len(members) > 0.9 * size and len(kids) <= 12):
                result.extend(kids)
            else:
                result.append(group(key, path, kids))
        return bounded(result)

    if size:
        group("Model", "", split(range(size), 0))
    return groups


def outline(nodes, groups):
    def item(index):
        if index >= len(nodes):
            g = groups[index - len(nodes)]
            label = g["path"] or g["name"]
            count = g["end"] - g["start"]
            return (
                f"<details><summary>{fmt(label)} <small>{count:,} nodes</small></summary>"
                + "".join(item(child) for child in g["children"])
                + "</details>"
            )
        node = nodes[index]
        name = node["name"]
        module = node.get("module")
        if module and module.split(".")[-1] != name:
            name = module.split(".")[-1] + " · " + name
        op = fmt(node["operator"])
        shape = fmt(node.get("shape", ""))
        return f'<div title="{fmt(module or name)}">{fmt(name)} <small>{op} · {shape}</small></div>'

    return '<div class="outline">' + "".join(item(i) for i in groups[-1]["children"]) + "</div>"


def render(nodes, uid, weights, inline):
    groups = build(nodes)
    if inline:
        return outline(nodes, groups)
    charts = {name: histogram(info) for name, info in weights.items() if "counts" in info}
    payload = json.dumps(
        {"nodes": nodes, "groups": groups, "charts": charts}, separators=(",", ":"), allow_nan=False
    )
    payload = payload.replace("<", "\\u003c")
    return f"""<div class="hierarchy" id="{uid}browser">
    <script type="application/json">{payload}</script>
    <div class="tools"><input type="search" aria-label="Find a module or operation" placeholder="Find a module or operation">
    <small aria-live="polite"></small><button aria-label="Zoom out">−</button><button aria-label="Reset zoom">100%</button><button aria-label="Zoom in">+</button></div>
    <div class="location"><nav aria-label="Graph path"></nav><div class="siblings"></div></div>
    <div class="viewport"><div class="plot"><div class="scroll"><div class="plane"></div></div></div>
    <div class="side"></div></div></div>"""
