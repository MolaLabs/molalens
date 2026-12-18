import hashlib

import pytest

from molalens import comparison

pd = pytest.importorskip("pandas")


@pytest.mark.parametrize("ext", ["csv", "parquet"])
def test_published_rows_survive_batches_and_reordering(tmp_path, monkeypatch, ext):
    monkeypatch.setattr(comparison, "_BATCH", 1)
    frame = pd.DataFrame({"seats": [12, 3, 12], "plan": ["team", "starter", "team"]})
    path = tmp_path / ("train." + ext)
    getattr(frame, "to_" + ext)(path, index=False)
    result = tmp_path / "rows"
    assert comparison.row_hashes([path], result) == 3
    assert hashlib.sha256(result.read_bytes()).hexdigest() == (
        "6760d7f461e3668d4c5c576759be73e312e45b9c021cf8e9ac6dfdb59169fb67"
    )
    with pytest.raises(ValueError):
        comparison.row_hashes([path], result, max_rows=2)
    assert result.stat().st_size == 24


def test_nested_cells_preserve_the_old_encoding(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"items":[1]}\n{"items":"[1]"}\n')
    result = tmp_path / "rows"
    assert comparison.row_hashes([path], result) == 2
    assert hashlib.sha256(result.read_bytes()).hexdigest() == (
        "57f7eb5b40ebb9086f85df371883201dfd7d979ee1b4075086c7f61a110083db"
    )
    assert comparison.row_hashes([path, "x.png"], result) is None


def test_mixed_shards_keep_the_common_dtype_and_respect_the_row_limit(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x,y\n1,2\n")
    b.write_text("y,x\n2,1.5\n")
    result = tmp_path / "rows"
    with pytest.raises(ValueError, match="Too many"):
        comparison.row_hashes([a, b], result, max_rows=1)
    assert not result.exists()
    assert comparison.row_hashes([a, b], result) == 2
    frame = pd.concat([pd.read_csv(a), pd.read_csv(b)], ignore_index=True)
    expected = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8")
    assert result.read_bytes() == comparison.np.sort(expected).tobytes()


def test_nested_tables_can_be_hashed_in_batches(tmp_path, monkeypatch):
    path = tmp_path / "chat.jsonl"
    path.write_text('{"items":[1]}\n{"items":[2]}\n')
    monkeypatch.setattr(comparison, "_BATCH", 1)
    monkeypatch.setattr(
        comparison, "_compatible", lambda *_: pytest.fail("whole table")
    )
    assert comparison.row_hashes([path], tmp_path / "rows") == 2
