"""Terminal, notebook and file views of the same measurements."""

import io
import json
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:,.5g}"
    return str(x)


def count(n, unit):
    return f"{n:,} {unit}" + ("" if n == 1 else "s")


def rate(x):
    if x is None:
        return "—"
    if 0 < x < 0.0001:
        return f"{100 * x:.3g}%"
    return f"{100 * x:.2f}%"


def signal(field):
    if field.get("top"):
        return [v["count"] for v in field["top"]]
    return field.get("distribution", {}).get("counts", [])


def spark(field):
    vals = signal(field)
    if not vals:
        return "—"
    step = max(1, (len(vals) + 15) // 16)
    return "".join(
        "▁▂▃▄▅▆▇█"[round(max(vals[i : i + step]) * 7 / max(vals))] for i in range(0, len(vals), step)
    )


def label_rows(data):
    labels = data["labels"]
    if "positive" in labels:
        yield ("All rows", labels)
        for group in data["splits"]:
            yield ("(missing split)" if group["name"] is None else fmt(group["name"]), group)
    else:
        for record in labels["counts"]:
            n = record["count"]
            yield (
                fmt(record["value"]),
                {"positives": n, "labeled": labels["labeled"], "rate": n / labels["labeled"]},
            )


class Profile:
    def __init__(self, data):
        self.data = data
        self.columns = data["columns"]
        self.rows = data["rows"]
        self.labels = data["labels"]
        self.splits = data["splits"]

    def __getitem__(self, key):
        return self.columns[key]

    def to_dict(self):
        return self.data

    def serve(self, *, port=0):
        """Serve a frozen local report until viewer.close(). Example: viewer = report.serve()."""
        from .viewer import Viewer

        return Viewer(self._html(), port)

    def export(self, path):
        """Write a standalone profile. Example: report.export('dataset.html')."""
        path = Path(path)
        if path.suffix == ".json":
            body = json.dumps(self.data, ensure_ascii=False, allow_nan=False, indent=2)
        elif path.suffix == ".html":
            body = self._html()
        else:
            raise ValueError("Choose .html or .json")
        path.write_text(body, encoding="utf-8")
        return path

    def _html(self):
        from .output import page

        return page(self.data)

    def _repr_html_(self):
        from .output import fragment

        return fragment(self.data)

    def __rich_console__(self, console, options):
        title = Text("◆  ", style="#82acff")
        title.append(self.data["name"], style="bold")
        title.append(f"   {count(self.rows, 'row')}   {count(len(self.columns), 'column')}", style="dim")
        yield title
        if self.labels:
            lab = self.labels
            target = self.data["target"]
            selected = "positive" in lab
            if selected:
                target += f" = {fmt(lab['positive'])}"
            yield Text(
                f"{target}    {lab['missing']:,} missing labels    {lab['invalid']:,} invalid",
                style="#9ac2fc",
            )
            table = Table(box=box.SIMPLE_HEAD, show_edge=False, header_style="bold #a6b8d3")
            table.add_column("Split" if selected else "Class")
            for key in ["Positive" if selected else "Count", "Labeled", "Share"]:
                table.add_column(key, justify="right")
            for i, (name, item) in enumerate(label_rows(self.data)):
                if i == 12:
                    table.caption = "First 12 rows · full results in JSON"
                    break
                table.add_row(
                    Text(name),
                    fmt(item["positives"]),
                    fmt(item["labeled"]),
                    Text(rate(item["rate"]), style="#6fd9bb"),
                )
            yield table
        wide = options.max_width >= 100
        table = Table(
            box=box.SIMPLE_HEAD, show_edge=False, header_style="bold #a6b8d3", row_styles=["", "on #1b2533"]
        )
        table.add_column("Column", no_wrap=True)
        table.add_column("Type", no_wrap=True)
        for key in (
            ["Missing", "Mean", "Std", "Median", "Min", "Max"] if wide else ["Missing", "Mean", "Median"]
        ):
            table.add_column(key, justify="right", no_wrap=True)
        table.add_column("Distribution", style="#82adff", no_wrap=True)
        for key, f in list(self.columns.items())[:20]:
            stats = ["mean", "std", "median", "min", "max"] if wide else ["mean", "median"]
            table.add_row(
                Text(key),
                f["kind"],
                Text(fmt(f["missing"]), style="#ffb38b" if f["missing"] else "dim"),
                *[fmt(f.get(k)) for k in stats],
                spark(f),
            )
        yield table
        note = (
            "Text statistics use character lengths."
            if any(f["kind"] == "text" for f in self.columns.values())
            else ""
        )
        sampled = sum(f.get("distribution", {}).get("method") == "sample" for f in self.columns.values())
        if sampled:
            note += f" Quantiles and length/value bins sampled for {sampled} columns."
        if len(self.columns) > 20:
            note += " Showing first 20 columns."
        if note:
            yield Text(note.strip(), style="dim")

    def show(self):
        Console().print(self)

    def __str__(self):
        buf = io.StringIO()
        Console(width=125, file=buf, force_terminal=False, force_jupyter=False).print(self)
        return buf.getvalue().rstrip()

    __repr__ = __str__
