from molalens.partitions import complete_checks, join_hashes, merge_hashes


def test_partitions_need_complete_hash_coverage():
    row = {"hash": "1" * 64, "split": "train"}
    left = merge_hashes({}, [row], 1)
    right = merge_hashes({}, [row | {"split": "test"}], 1)
    assert merge_hashes({}, [row], 2) is None
    assert merge_hashes({}, [{}], 1) is None
    assert join_hashes(None, right) is None
    groups = join_hashes(left, right)
    report = {
        "coverage": {"scan": {"processed": 2, "complete": True}},
        "checks": [{"name": "duplicate"}, {"name": "split leakage"}],
        "previews": [row | {"issues": []}],
        "warnings": [],
    }
    complete_checks(report, groups)
    assert report["previews"][0]["issues"] == ["duplicate", "split leakage"]
    assert report["checks"][0]["groups"] == 1
    assert report["checks"][1]["count"] == 2
    assert report["checks"][1]["status"] == "fail"
    assert left[row["hash"]][0] == 1


def test_many_unique_hashes_do_not_grow_checkpoint():
    rows = [{"hash": f"{i:064x}"} for i in range(8193)]
    assert merge_hashes({}, rows, len(rows)) is None
