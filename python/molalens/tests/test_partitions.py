import sqlite3

import pytest
from molalens.index import hash_batches
from molalens.partitions import (
    BATCH_BYTES,
    Equality,
    complete_checks,
    unpack_hashes,
)


def test_ordered_frames_over_one_hundred_thousand_records(tmp_path):
    revision = "a" * 32
    (tmp_path / "current").write_text(revision)
    target = tmp_path / revision
    target.mkdir()
    with sqlite3.connect(target / "index.sqlite") as db:
        db.execute("CREATE TABLE records(collection,hash,split)")
        db.executemany(
            "INSERT INTO records VALUES('examples',?,'private-split')",
            ((f"{i:064x}",) for i in range(100_001)),
        )
        db.executemany(
            "INSERT INTO records VALUES('examples',?,?)",
            [("0" * 64, ""), ("0" * 64, "other"), ("f" * 64, "")],
        )
        db.execute("INSERT INTO records VALUES('files','ignored','')")
    db.close()
    previous = None
    rows = groups = 0
    for frame in hash_batches(tmp_path):
        assert len(frame) <= BATCH_BYTES
        assert b"private-split" not in frame
        for key, count, first, last in unpack_hashes(frame):
            assert previous is None or previous < key
            if key == bytes(32):
                assert count == 3 and first and last and first != last
            if key == bytes.fromhex("f" * 64):
                assert first is last is None
            previous = key
            rows += count
            groups += 1
    assert (rows, groups) == (100_004, 100_002)


@pytest.mark.parametrize("data", [b"", b"x", bytes(105), bytes(BATCH_BYTES + 1)])
def test_bad_hash_frame(data):
    with pytest.raises(ValueError):
        list(unpack_hashes(data))


def test_partitions_need_complete_hash_coverage():
    key = "a" * 64
    report = {
        "coverage": {"scan": {"processed": 2, "complete": True}},
        "checks": [
            {"name": "duplicate", "status": "unknown"},
            {"name": "split leakage", "status": "unknown"},
        ],
        "previews": [{"hash": key, "issues": []}],
        "warnings": [],
    }
    complete_checks(report, Equality(1, 0, 0, 0, 0, False), {})
    assert report["warnings"] and report["checks"][0]["status"] == "unknown"
    complete_checks(report, Equality(2, 2, 1, 2, 1, True), {key: (True, True)})
    assert report["previews"][0]["issues"] == ["duplicate", "split leakage"]
    assert report["checks"][0]["groups"] == 1
    assert report["checks"][1]["count"] == 2
    assert report["checks"][1]["status"] == "fail"
    assert report["checks"][1]["message"] == "2 affected in 1 group"
