"""Identify a source without reading its payload."""

import json
from pathlib import Path

from moladata import _data

from .schema import validate_report


class UnknownFormat(ValueError):
    pass


def probe_reader(name, size, read):
    """Probe a seekable object using read(offset, length)."""
    result = json.loads(_data.probe(Path(name).name, size, read))
    if "error" in result:
        raise UnknownFormat(result["error"])
    return validate_report(result)


def probe(path):
    """Read bounded metadata from a local file."""
    path = Path(path)
    with path.open("rb") as stream:

        def read(start, length):
            stream.seek(start)
            return stream.read(length)

        return probe_reader(path.name, path.stat().st_size, read)


def identify(files, read):
    """Probe relative names and sizes using read(index, offset, length)."""
    result = json.loads(_data.probe_files(files, read))
    if "error" in result:
        raise UnknownFormat(result["error"])
    return validate_report(result)


def folder(path):
    """Identify a bounded set of regular files without following symlinks."""
    import os
    from itertools import islice

    def entries():
        for directory, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(names):
                item = Path(directory) / name
                if (
                    not name.startswith(".")
                    and not item.is_symlink()
                    and item.is_file()
                ):
                    yield item

    paths = list(islice(entries(), 10001))
    files = [(f.relative_to(path).as_posix(), f.stat().st_size) for f in paths[:10000]]

    def read(i, start, length):
        with paths[i].open("rb") as stream:
            stream.seek(start)
            return stream.read(length)

    result = identify(files, read)
    result["source"]["name"] = path.name
    if len(paths) > 10000:
        result["warnings"].append("Identification limited to the first 10,000 files.")
        result["source"].pop("size_bytes", None)
        result["source"].pop("files", None)
    return result
