"""Save a trusted Python report to the local workspace."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from server import ROOT, publish


def save(name, *reports, library=ROOT / "library", examples=False):
    """Save model views or a dataset profile. Example: save("Net", model.graph(x), model.weights(bins=32))."""
    if not reports or not name.strip():
        raise ValueError("Provide a name and a report")
    root = Path(library).resolve()
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder) / "ready"
        tmp.mkdir()
        panels = None
        first = reports[0]
        if hasattr(first, "columns") or hasattr(first, "images"):
            if len(reports) != 1:
                raise ValueError("Use one dataset profile per entry")
            data = first.to_dict()
            if examples and hasattr(first, "examples"):
                data = data | {"examples": first.examples}
            kind = "datasets"
        else:
            from molamodel import html
            from molamodel.output import tab_name

            kind = "models"
            data = next((r for r in reports if r.title == "Weights"), first).to_dict()
            panels = [tab_name(r) for r in reports]
            (tmp / "view.html").write_text(html(*reports), encoding="utf-8")
            for r in reports:
                if r.title == "Self-attention":
                    r.export(tmp / "heads.npz")
                    break
        encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        (tmp / "mola.json").write_bytes(encoded)
        # HTML has random element IDs. Hash the measurements and opt-in previews.
        digest = hashlib.sha256(encoded)
        if panels:
            import numpy as np

            for r in reports:
                digest.update(
                    json.dumps(
                        r.to_dict(), allow_nan=False, separators=(",", ":")
                    ).encode()
                )
                for part in (
                    r.preview if isinstance(r.preview, (list, tuple)) else [r.preview]
                ):
                    if isinstance(part, np.ndarray):
                        digest.update(part.tobytes())
                    else:
                        digest.update(str(part).encode())
        return publish(
            root, tmp, name.strip(), "Python", digest.hexdigest(), kind, {}, panels
        )
