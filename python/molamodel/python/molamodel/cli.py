"""View an exported report or inspect a local model file."""

import argparse
from pathlib import Path

from .viewer import Viewer
from .weights import inspect_file


def main(argv=None):
    parser = argparse.ArgumentParser(prog="molamodel")
    view = parser.add_subparsers(required=True).add_parser("view")
    view.add_argument("file", type=Path, help="Trusted HTML report, ONNX or SafeTensors file")
    view.add_argument("--port", type=int, default=0, help="Local port (default: choose an available port)")
    args = parser.parse_args(argv)
    try:
        path = args.file
        if path.suffix.lower() == ".html":
            viewer = Viewer(path.read_text(encoding="utf-8"), args.port)
        else:
            viewer = inspect_file(path).serve(port=args.port)
        with viewer:
            print(f"{viewer.url}  ·  Ctrl+C to stop", flush=True)
            viewer.wait()
    except KeyboardInterrupt:
        return
    except (ValueError, TypeError, OSError, ImportError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
