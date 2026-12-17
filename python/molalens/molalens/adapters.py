"""Load only an adapter selected explicitly by a trusted Python caller."""

import importlib
import runpy
from pathlib import Path


def adapter(fn=None, *, spec=None):
    """Mark a generator for --adapter and attach its optional declared spec."""

    def register(func):
        func.__lens_spec__ = spec or {}
        return func

    return register if fn is None else register(fn)


def load(value):
    if callable(value):
        return value
    source = str(value)
    if source.endswith(".py"):
        path = Path(source)
        if not path.is_file():
            raise ValueError("Adapter file not found")
        names = runpy.run_path(str(path))
        entries = [
            v for v in names.values() if callable(v) and hasattr(v, "__lens_spec__")
        ]
        if len(entries) != 1:
            raise ValueError("Mark one function with @molalens.adapter")
        return entries[0]
    module, separator, name = source.partition(":")
    if not separator or not module or not name:
        raise ValueError("Choose file.py or package.module:function")
    fn = getattr(importlib.import_module(module), name)
    if not callable(fn):
        raise TypeError("Adapter is not callable")
    return fn
