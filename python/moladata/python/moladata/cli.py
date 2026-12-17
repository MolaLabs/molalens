"""Run with moladata transactions.parquet --target fraud --positive true."""

import argparse
import json
import sys
from pathlib import Path

from .dataset import Dataset
from .sources import media_source


def literal(s):
    try:
        return json.loads(s)
    except ValueError:
        return s


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    view = argv[:1] == ["view"]
    if view:
        argv.pop(0)
    parser = argparse.ArgumentParser(
        prog="moladata view" if view else "moladata",
        description="Show a dataset or saved HTML report on 127.0.0.1"
        if view
        else "Profile a local dataset. Use moladata view FILE for a local browser view.",
    )
    if view:
        parser.add_argument(
            "--port", type=int, default=0, help="Local port (default: choose an available port)"
        )
    parser.add_argument("file")
    for field in ("image", "mask", "prompt", "answer", "caption", "messages", "id", "root"):
        parser.add_argument("--" + field)
    parser.add_argument("--previews", type=int, default=None)
    parser.add_argument("--background", type=int)
    parser.add_argument("--classes", type=json.loads, help="JSON mapping from class IDs to names")
    parser.add_argument("--target")
    parser.add_argument("--positive", type=literal)
    parser.add_argument("--split")
    parser.add_argument("--columns", nargs="+")
    parser.add_argument("--sample-size", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("-o", "--output", action="append", default=[])
    args = vars(parser.parse_args(argv))
    port = args.pop("port", 0)
    paths = args.pop("output")
    source = args.pop("file")
    try:
        if view and Path(source).suffix.lower() == ".html":
            from .viewer import Viewer

            if paths:
                parser.error("Use --output with a dataset")
            viewer = Viewer(Path(source).read_text(encoding="utf-8"), port)
        else:
            if args["previews"] is None:
                visual = media_source(source) or any(
                    args[k] for k in ("image", "mask", "caption", "prompt", "messages")
                )
                args["previews"] = 12 if view and visual else 0
            profile = Dataset(source).profile(**args)
            for path in paths:
                profile.export(path)
            if not view:
                profile.show()
                return
            viewer = profile.serve(port=port)
        with viewer:
            print(f"{viewer.url}  ·  Ctrl+C to stop", flush=True)
            viewer.wait()
    except KeyboardInterrupt:
        return
    except (ValueError, TypeError, OSError, ImportError, KeyError) as exc:
        parser.error(str(exc))
