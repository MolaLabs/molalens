"""Sorted row fingerprints for comparing published dataset versions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyarrow import parquet

_TABLES = {".csv", ".tsv", ".jsonl", ".ndjson", ".pq", ".parquet"}
_BATCH = 65536


def _read(pd, path, batch):
    suffix = path.suffix.lower()
    if suffix in (".pq", ".parquet"):
        if not batch:
            yield pd.read_parquet(path)
            return
        with parquet.ParquetFile(path) as table:
            for rows in table.iter_batches(batch_size=batch, use_pandas_metadata=True):
                yield rows.to_pandas()
            if not table.metadata.num_rows:
                yield table.schema_arrow.empty_table().to_pandas()
        return
    if suffix in (".csv", ".tsv"):
        data = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", chunksize=batch)
    else:
        data = pd.read_json(path, lines=True, chunksize=batch)
    if batch:
        with data:
            yield from data
    else:
        yield data


def _nested(value):
    if isinstance(value, (str, list, dict, np.ndarray)):
        return json.dumps(value, sort_keys=True, default=np.ndarray.tolist)
    return value


def _hash(pd, frame):
    order = sorted(range(frame.shape[1]), key=lambda i: str(frame.columns[i]))
    return pd.util.hash_pandas_object(frame.iloc[:, order], index=False).to_numpy(
        dtype="<u8"
    )


def _write(pd, paths, output, max_rows, *, nested=False):
    schema = None
    count = 0
    for path in paths:
        for frame in _read(pd, path, _BATCH):
            count += len(frame)
            if max_rows is not None and count > max_rows:
                raise ValueError("Too many rows for comparison")
            types = frame.dtypes.sort_index(key=lambda names: names.map(str))
            if schema is None:
                schema = types
            if not schema.equals(types):
                return False
            if nested:
                for name in frame.select_dtypes(include="object"):
                    frame[name] = frame[name].map(_nested)
            output.write(_hash(pd, frame).tobytes())
    return True


def _compatible(pd, paths, output):
    # Older versions inferred a common dtype across shards and encoded nested cells together.
    frames = [frame for path in paths for frame in _read(pd, path, None)]
    data = pd.concat(frames, ignore_index=True)
    try:
        values = _hash(pd, data)
    except TypeError:
        for name in data.select_dtypes(include="object"):
            data[name] = data[name].map(_nested)
        values = _hash(pd, data)
    output.write(values.tobytes())


def row_hashes(files, output, *, max_rows=None):
    """Write sorted little-endian uint64 hashes, preserving duplicate rows.

    Pass the complete set of original tables. Mixed media have no row hashes.
    Requires the comparison extra.

    >>> row_hashes(["train.csv", "test.csv"], "rows.bin")
    1200
    """
    paths = [Path(file) for file in files]
    if not paths or any(p.suffix.lower() not in _TABLES for p in paths):
        return None
    import pandas as pd

    output = Path(output)
    if any(path.resolve() == output.resolve() for path in paths):
        raise ValueError("The output must be separate from the input tables")
    with TemporaryDirectory(dir=output.parent) as work:
        result = Path(work) / "rows"
        with result.open("wb") as stream:
            try:
                complete = _write(pd, paths, stream, max_rows)
            except TypeError:
                # The old encoder escaped strings in every object column for nested tables.
                stream.seek(0)
                stream.truncate()
                complete = _write(pd, paths, stream, max_rows, nested=True)
            if not complete:
                if max_rows is not None:
                    count = 0
                    for path in paths:
                        for frame in _read(pd, path, _BATCH):
                            count += len(frame)
                            if count > max_rows:
                                raise ValueError("Too many rows for comparison")
                stream.seek(0)
                stream.truncate()
                _compatible(pd, paths, stream)
        rows = result.stat().st_size // 8
        if max_rows is not None and rows > max_rows:
            raise ValueError("Too many rows for comparison")
        if rows:
            values = np.memmap(result, mode="r+", dtype="<u8")
            values.sort()
            del values
        result.replace(output)
    return rows
