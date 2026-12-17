"""The lens command."""

import argparse
import json
import sys

from rich.console import Console
from rich.table import Table

from . import check, diff, inspect, report, view


def show(data):
    console = Console(highlight=False, markup=False)
    console.print(
        data.get("source", {}).get("name") or data["kind"].title(), style="bold blue"
    )
    structure = data.get("structure", {})
    if structure:
        console.print(
            " · ".join([structure.get("format", "unknown"), *data["modalities"]])
        )
    for warning in data.get("warnings", []):
        console.print(warning, style="yellow")
    coverage = data.get("coverage", {}).get("sample")
    if coverage:
        console.print(
            f"{coverage.get('method')} · {coverage.get('processed'):,} of {coverage.get('total') if coverage.get('total') is not None else 'unknown'}"
        )
    for rows, keys in [
        (structure.get("layers"), ("name", "dtype", "shape", "params", "share")),
        (data.get("layers"), ("name", "status", "relative_l2")),
        (
            data.get("stats", {}).get("columns"),
            ("name", "type", "role", "mean", "missing"),
        ),
        (data.get("stats", {}).get("classes"), ("name", "images", "instances")),
        (data.get("checks"), ("status", "name", "message")),
    ]:
        if not rows:
            continue
        table = Table(
            *(
                "Records"
                if k == "images" and "image" not in data.get("modalities", [])
                else k.replace("_", " ").title()
                for k in keys
            ),
            box=None,
            padding=(0, 1),
        )
        for row in rows[:50]:

            def fmt(v):
                if isinstance(v, float):
                    return f"{v:.5g}"
                return str(v) if v is not None else "—"

            table.add_row(
                *(fmt(row.get(k)) for k in keys),
                style={"fail": "red", "warning": "yellow", "pass": "green"}.get(
                    row.get("status")
                ),
            )
        console.print(table)
        if len(rows) > 50:
            console.print(
                f"Showing 50 of {len(rows)}. Use --json for all returned records."
            )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lens")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "check", "diff", "report", "view"):
        p = commands.add_parser(name)
        if name in {"check", "diff", "inspect"}:
            p.add_argument("--json", action="store_true")
        if name in {"check", "report", "inspect"}:
            p.add_argument("--full", action="store_true")
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--limit", type=int, default=1000)
        if name == "inspect":
            p.add_argument("source")
            p.add_argument("select", nargs="?")
            p.add_argument(
                "--adapter",
                help="Run trusted local Python from file.py or module:function",
            )
            p.add_argument(
                "--output", help="Directory for a queryable index and Parquet sidecars"
            )
            p.add_argument("--max-characters", type=int, default=8192)
        elif name == "report":
            p.add_argument("sources", nargs="+")
            p.add_argument("-o", "--output", required=True)
            p.add_argument("--examples", type=int, default=20)
        elif name == "view":
            p.add_argument("sources", nargs="*")
            p.add_argument("--root")
            p.add_argument("--port", type=int, default=0)
            p.add_argument("--no-browser", dest="open_browser", action="store_false")
        else:
            p.add_argument("sources", nargs=2)
    args = vars(parser.parse_args(argv))
    name = args.pop("command")
    machine = args.pop("json", False)
    sources = args.pop("sources", [])
    try:
        if name == "view":
            view(*sources, **args)
            return 0
        if name == "report":
            path = report(*sources, **args)
            print(f"{path.name} · {path.stat().st_size:,} bytes")
            return 0
        if name == "inspect":
            if args["adapter"]:
                print(
                    "Running explicitly selected adapter as trusted Python.",
                    file=sys.stderr,
                )
            data = inspect(**args)
        elif name == "diff":
            data = diff(*sources)
        else:
            data = check(*(inspect(p, **args) for p in sources))
        if machine:
            print(json.dumps(data, allow_nan=False))
        else:
            show(data)
        return int(name == "check" and data["status"] == "fail")
    except KeyboardInterrupt:
        return 130
    except Exception as error:  # noqa: BLE001 - adapter failures also use the CLI error envelope
        print(
            json.dumps({"error": str(error)}) if machine else f"lens: {error}",
            file=sys.stderr,
        )
        return 2
