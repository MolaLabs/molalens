"""Portable results with terminal and notebook representations."""

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rich import box
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text


def _plain(x):
    if isinstance(x, (tuple, list)):
        return [_plain(i) for i in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.5g}"
    if isinstance(v, (list, tuple)):
        return " × ".join(map(str, v)) or "scalar"
    return str(v)


@dataclass
class Report:
    title: str
    rows: list[dict]
    details: dict = field(default_factory=dict)
    values: object = None
    _check: object = field(default=None, repr=False)

    preview: object = field(default=None, repr=False)

    def summary(self):
        return self

    def validate(self):
        """Run the method's diagnostic on demand. Example: result.validate()."""
        if self._check is None:
            raise ValueError(
                "This method has no automatic validation. Check the target and reference manually."
            )
        return self._check()

    def to_dict(self):
        return _plain(
            {
                "schema": 1,
                "title": self.title,
                "details": self.details,
                "rows": self.rows,
                "values": self.values,
            }
        )

    def inline(self, *reports):
        """Show reports as tabs in a notebook. Example: graph.inline(weights, attribution)."""
        return InlineReports((self, *reports))

    def serve(self, *reports, port=0):
        """Open a loopback viewer. Example: viewer = graph.serve(weights, attribution)."""
        from .output import html
        from .viewer import Viewer

        return Viewer(html(self, *reports), port)

    def export(self, path):
        """Write a local JSON or HTML report. Example: report.export("weights.html")."""
        path = Path(path)
        if path.suffix == ".html":
            path.write_text(self._html(), encoding="utf-8")
        elif path.suffix == ".json":
            path.write_text(json.dumps(self.to_dict(), allow_nan=False, indent=2), encoding="utf-8")
        else:
            raise ValueError("Choose .json or .html")
        return path

    def __rich_console__(self, console, options):
        width = options.max_width
        heading = Text("◆  ", style="#78a8ff")
        heading.append(self.title, style="bold")
        if self.rows:
            heading.append(f"   {len(self.rows):,}", style="dim")
        note = Text()
        for k, v in self.details.items():
            if note:
                note.append("    ")
            note.append(str(k).replace("_", " ") + " ", style="dim")
            note.append(_fmt(v), style="#9ac2fc")
        yield Group(heading, note) if note else heading
        if not self.rows:
            return
        cols = list(dict.fromkeys(k for row in self.rows for k in row))
        display = self.rows[:20]
        compact = width < 85 and len(cols) > 5
        if compact:
            cols = cols[:5]
        table = Table(
            box=box.SIMPLE_HEAD,
            padding=(0, 1),
            collapse_padding=True,
            show_edge=False,
            header_style="bold #a6b8d3",
            border_style="#48536a",
            row_styles=["", "on #1b2533"],
        )
        for col in cols:
            numeric = any(isinstance(r.get(col), (int, float, np.number)) for r in display)
            table.add_column(
                col.replace("_", " ").capitalize(),
                justify="right" if numeric else "left",
                no_wrap=True,
                overflow="ellipsis",
                max_width=max(16, width // 2),
            )
        for row in display:
            items = []
            for col in cols:
                raw = row.get(col)
                cell = Text(_fmt(raw))
                if col in ("effect", "delta", "contribution") and raw is not None:
                    cell = Text(f"{raw:+.5g}", style="#6fd9bb" if raw >= 0 else "#ffaa88")
                if col in ("signal", "distribution"):
                    cell.stylize("#82adff")
                if col in ("nan", "inf", "invalid") and raw:
                    cell.stylize("bold #ffaa88")
                items.append(cell)
            table.add_row(*items)
        yield table
        if len(display) < len(self.rows) or compact:
            yield Text(
                f"Showing {len(display)} of {len(self.rows)} rows · {len(cols)} columns · full data in .rows",
                style="dim",
            )

    def __str__(self):
        out = io.StringIO()
        Console(width=118, force_terminal=False, force_jupyter=False, file=out).print(self)
        return out.getvalue().rstrip()

    def __repr__(self):
        return str(self)

    def show(self):
        """Draw a Rich table at the terminal width. Example: m.summary().show()."""
        Console().print(self)

    def _html(self):
        from .output import html

        return html(self)

    def _repr_html_(self):
        from .output import inline

        return inline(self)


@dataclass(repr=False)
class InlineReports:
    reports: tuple

    def _repr_html_(self):
        from .output import inline

        return inline(*self.reports)

    def __repr__(self):
        return " · ".join(r.title for r in self.reports)


def effects(title, names, values, details, *, key="feature", label="effect", check=None):
    v = np.asarray(values, dtype=float).ravel()
    if len(names) != len(v):
        raise ValueError("Expected one name per attribution")
    scale = np.abs(v).max(initial=0) or 1
    rows = [
        {key: str(names[i]), label: float(v[i]), "signal": "▰" * round(14 * abs(v[i]) / scale)}
        for i in np.argsort(-np.abs(v), kind="stable")
    ]
    return Report(title, rows, details, v, check)


def completeness(score, base, values):
    total = float(np.sum(values))
    residual = score - base - total
    return Report(
        "Additivity check",
        [{"score": score, "baseline": base, "sum": total, "residual": residual}],
        {"check": "baseline + sum = score"},
    )


def spark(values, width=18):
    a = np.asarray(values, dtype=float).ravel()
    if not len(a):
        return ""
    peaks = [np.max(np.abs(g)) for g in np.array_split(a, min(width, len(a)))]
    return "".join("▁▂▃▄▅▆▇█"[round(7 * p / (max(peaks) or 1))] for p in peaks)
