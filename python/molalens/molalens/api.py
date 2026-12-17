"""Local inspection and export."""

import json
from importlib.resources import files
from pathlib import Path

from . import datasets, models
from .privacy import portable
from .probe import folder, probe
from .schema import validate_report


def inspect(
    source,
    select=None,
    *,
    full=False,
    seed=42,
    limit=1000,
    output=None,
    adapter=None,
    max_characters=8192,
    cancel=None,
    progress=None,
):
    """Inspect a bounded sample. Pass full=True for all records.

    >>> inspect("train.csv", "score")["kind"]
    'dataset'
    """
    path = Path(source).expanduser().resolve(strict=True)
    if not path.is_file() and not path.is_dir():
        raise ValueError("Select a regular file or directory")
    if not 1 <= limit <= 1_000_000 or not 0 <= seed < 2**64:
        raise ValueError("Choose a positive sample limit and unsigned 64-bit seed")
    if adapter is not None:
        result = {
            "schema_version": 1,
            "kind": "dataset",
            "modalities": [],
            "source": {"name": path.name},
            "structure": {},
            "stats": {},
            "spec": {},
            "settings": {},
            "warnings": [],
            "previews": [],
            "checks": [],
            "coverage": {},
            "sidecars": [],
            "capabilities": [],
        }
    else:
        result = folder(path) if path.is_dir() else probe(path)
    options = {
        "full": full,
        "seed": seed,
        "limit": limit,
        "output": Path(output) if output else None,
    }
    if result["kind"] == "model":
        result = models.inspect(path, result, select=select, **options)
    else:
        result = datasets.inspect(
            path,
            result,
            adapter=adapter,
            max_characters=max_characters,
            cancel=cancel,
            progress=progress,
            **options,
        )
        if select:
            columns = [
                c for c in result["stats"].get("columns", []) if c["name"] == select
            ]
            if not columns:
                raise ValueError(f"No column named {select}")
            result["settings"]["column"] = select
            result["stats"]["columns"] = columns
            for sample in result["previews"]:
                if "values" in sample:
                    sample["values"] = {select: sample["values"].get(select)}
    return validate_report(portable(result))


def render(payload):
    template = (
        files("molalens").joinpath("assets/viewer.html").read_text(encoding="utf-8")
    )
    marker = "<!--LENS_DATA-->"
    if template.count(marker) != 1:
        raise RuntimeError("Rebuild the Lens viewer")
    data = json.dumps(portable(payload), allow_nan=False, separators=(",", ":"))
    for char in "<>&":
        data = data.replace(char, f"\\u{ord(char):04x}")
    return template.replace(marker, data)


def report(*sources, output="report.html", examples=20, state=None, **options):
    """Write an offline report with at most 20 examples by default.

    >>> report("train.csv", output="train.html").name
    'train.html'
    """
    if not sources or not 0 <= examples <= 100:
        raise ValueError("Select sources and 0–100 examples")
    destination = Path(output)
    if (
        destination.suffix.lower() != ".html"
        or destination.is_symlink()
        or any(
            not isinstance(s, dict) and Path(s).resolve() == destination.resolve()
            for s in sources
        )
    ):
        raise ValueError("Choose a separate .html output file")
    reports = []
    for source in sources:
        result = (
            validate_report(source)
            if isinstance(source, dict)
            else inspect(source, **options)
        )
        reports.append(
            result
            | {
                "previews": result["previews"][:examples],
                "sidecars": [],
                "capabilities": [c for c in result["capabilities"] if c != "index"],
            }
        )
    html = render({"reports": reports, "state": state or {}})
    destination.write_text(html, encoding="utf-8")
    return destination


def view(*sources, root=None, port=0, open_browser=True):
    """Start a local workspace. Interrupt to close it.

    >>> view("train.csv")  # doctest: +SKIP
    """
    from .server import serve

    return serve(sources, root, port, open_browser)
