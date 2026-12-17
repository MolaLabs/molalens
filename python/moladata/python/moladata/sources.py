"""Read local files and in-memory tables in batches."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import csv, ipc, parquet

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".gif"}


def media_source(source):
    return isinstance(source, (str, Path)) and (
        Path(source).is_dir() or Path(source).suffix.lower() in IMAGE_SUFFIXES | {".jsonl", ".ndjson"}
    )


def project(batch, columns):
    if len(set(batch.schema.names)) != len(batch.schema):
        raise ValueError("Duplicate column names")
    if columns is not None:
        missing = set(columns) - set(batch.schema.names)
        if missing:
            raise ValueError(f"Unknown columns: {sorted(missing)}")
        return batch.select(columns)
    return batch


def pieces(batch, size):
    if not len(batch):
        yield batch
    for start in range(0, len(batch), size):
        yield batch.slice(start, size)


def read(source, columns, batch_size, csv_types):
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            with parquet.ParquetFile(path) as file:
                schema = file.schema_arrow
                yield project(schema.empty_table(), columns)
                yield from file.iter_batches(batch_size=batch_size, columns=columns)
            return
        if suffix in (".csv", ".tsv"):
            opts = csv.ConvertOptions(
                include_columns=columns or [],
                column_types=csv_types,
                strings_can_be_null=True,
                null_values=[""],
            )
            with csv.open_csv(
                path,
                convert_options=opts,
                parse_options=csv.ParseOptions(delimiter="\t" if suffix == ".tsv" else ","),
            ) as reader:
                yield project(reader.schema.empty_table(), columns)
                for batch in reader:
                    yield from pieces(batch, batch_size)
            return
        if suffix in (".arrow", ".ipc", ".feather"):
            with pa.memory_map(str(path), "r") as f:
                try:
                    file = ipc.open_file(f)
                except pa.ArrowInvalid:
                    f.seek(0)
                    yield from read(ipc.open_stream(f), columns, batch_size, None)
                    return
                yield project(file.schema.empty_table(), columns)
                for i in range(file.num_record_batches):
                    yield from pieces(project(file.get_batch(i), columns), batch_size)
            return
        raise ValueError("Choose CSV, TSV, Parquet or Arrow IPC")
    if isinstance(source, pa.RecordBatchReader):
        yield project(source.schema.empty_table(), columns)
        for batch in source:
            yield from pieces(project(batch, columns), batch_size)
        return
    if isinstance(source, pa.RecordBatch):
        yield from pieces(project(source, columns), batch_size)
        return
    if isinstance(source, pa.Table):
        table = project(source, columns)
    elif isinstance(source, Mapping):
        table = project(pa.table(source), columns)
    elif isinstance(source, np.ndarray):
        if source.ndim != 2:
            raise ValueError("Expected a two-dimensional array")
        names = {f"x{i}": i for i in range(source.shape[1])}
        keys = columns or list(names)
        if set(keys) - names.keys():
            raise ValueError(f"Unknown columns: {sorted(set(keys) - names.keys())}")
        for start in range(0, max(1, len(source)), batch_size):
            yield pa.record_batch({key: source[start : start + batch_size, names[key]] for key in keys})
        return
    elif hasattr(source, "__arrow_c_stream__") and not hasattr(source, "iloc"):
        yield from read(pa.RecordBatchReader.from_stream(source), columns, batch_size, None)
        return
    elif hasattr(source, "iloc"):
        for start in range(0, max(1, len(source)), batch_size):
            yield project(
                pa.Table.from_pandas(source.iloc[start : start + batch_size], preserve_index=False), columns
            )
        return
    else:
        raise TypeError("Pass a path, Arrow table or reader, data frame, NumPy matrix or column mapping")
    yield table.slice(0, 0)
    yield from table.to_batches(max_chunksize=batch_size)
