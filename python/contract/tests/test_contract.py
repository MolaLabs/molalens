"""The contract reads saved reports without the native file readers."""

import json
import subprocess
import sys

import pytest


def test_saved_interfaces_do_not_load_file_readers():
    from molalens_contract import check

    report = {
        "schema_version": 1,
        "source": {"probe_sha256": "a" * 64},
        "settings": {},
        "modalities": [],
        "checks": [],
        "warnings": [],
        "capabilities": [],
        "previews": [],
        "structure": {},
        "stats": {},
        "coverage": {"sample": {"processed": 1}},
        "sidecars": [],
    }
    dataset = report | {
        "kind": "dataset",
        "spec": {"modalities": ["tabular"], "fields": [{"name": "x"}]},
    }
    model = report | {
        "kind": "model",
        "spec": {"input_modality": "tabular", "columns": ["x"]},
    }
    result = check(model, dataset)
    assert result["status"] == "pass"
    with pytest.raises(ValueError, match="Expected a Lens Report"):
        check(model, "original.csv")
    script = """
import json, sys
from molalens_contract import check
print(json.dumps(check(*json.load(sys.stdin))))
assert {"molalens", "moladata", "molamodel"}.isdisjoint(sys.modules)
"""
    assert (
        json.loads(
            subprocess.check_output(
                [sys.executable, "-I", "-c", script],
                input=json.dumps([model, dataset]).encode(),
            )
        )
        == result
    )
