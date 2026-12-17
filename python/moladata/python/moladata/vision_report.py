"""Display population statistics and opt-in linked previews."""

from dataclasses import dataclass
from html import escape

from rich import box
from rich.table import Table
from rich.text import Text

from .report import Profile, count, fmt, rate


class VisionProfile(Profile):
    def __init__(self, data, examples):
        self.data = data
        self.rows = data["rows"]
        self.images = data["images"]
        self.masks = data.get("masks")
        self.language = data.get("language")
        self.quality = data["quality"]
        self.examples = examples

    def _html(self):
        from .vision_output import render

        title = escape(self.data["name"])
        return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title} · MolaData</title><body style="background:#1c1c1c;margin:0">{render(self)}</body></html>'

    def inline(self, *, start=0, limit=4):
        """Show part of the preview sample in a notebook. Example: report.inline(start=4)."""
        if start < 0 or limit < 0 or (start and start >= len(self.examples)):
            raise ValueError("Choose a valid sample start and nonnegative limit")
        return InlineVision(self, start, limit)

    def _repr_html_(self):
        return self.inline()._repr_html_()

    def __rich_console__(self, console, options):
        heading = Text("◆  ", style="#82acff")
        heading.append(self.data["name"], style="bold")
        heading.append(f"   {count(self.rows, 'record')}", style="dim")
        yield heading
        for name, value, denom in metrics(self):
            yield Text(f"{name}   {value:,}" + (f" / {denom:,}" if denom is not None else ""))
        table = Table(
            "Field",
            "Count",
            "Min",
            "Mean",
            "Median",
            "Max",
            box=box.SIMPLE_HEAD,
            header_style="bold #a6b8d3",
        )
        for key, d in measures(self):
            if d["count"]:
                table.add_row(key, *[fmt(d[k]) for k in ("count", "min", "mean", "median", "max")])
        yield table
        if self.masks:
            table = Table(
                "Class", "Images", "Pixels", "Share", box=box.SIMPLE_HEAD, header_style="bold #a6b8d3"
            )
            for c in self.masks["classes"][:20]:
                table.add_row(Text(c["name"]), fmt(c["images"]), fmt(c["pixels"]), rate(c["share"]))
            yield table
        for issue, n in self.quality["counts"].items():
            yield Text(f"{issue.capitalize()}   {n:,}", style="#ffbd83")


@dataclass(repr=False)
class InlineVision:
    profile: VisionProfile
    start: int
    limit: int

    def _repr_html_(self):
        from .vision_output import render

        return render(self.profile, inline=True, start=self.start, limit=self.limit)

    def __repr__(self):
        return str(self.profile)


def metrics(p):
    yield "Readable images", p.images["readable"], p.rows
    if p.masks:
        yield "Aligned masks", p.masks["aligned"], p.rows
    if p.language:
        yield "Complete pairs", p.language["complete"], p.rows
    if not p.masks and not p.language:
        yield "Pixels scanned", p.images["pixels"], None
    yield "Flagged records", p.quality["flagged"], None


def measures(p):
    yield "Width (px)", p.images["width"]
    yield "Height (px)", p.images["height"]
    if p.language:
        for key in ("turns", "prompt", "answer", "caption"):
            if key == "turns" and p.language["mode"] != "messages":
                continue
            yield key.capitalize() + (" (chars)" if key != "turns" else ""), p.language[key]
