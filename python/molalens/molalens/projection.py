"""Read selected question and answer fields from Parquet in source order."""

import json

import pyarrow.parquet as pq


def _names(schema, key):
    raw = (schema.metadata or {}).get(b"huggingface")
    if not key or not raw or len(raw) > 1024**2:
        return []
    try:
        labels = json.loads(raw)["info"]["features"][key]["names"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return []
    if not isinstance(labels, list) or len(labels) > 32:
        return []
    return (
        labels
        if all(isinstance(s, str) and len(s) <= 80 and "\0" not in s for s in labels)
        else []
    )


def _text(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, str, float)):
        return str(value)
    raise ValueError("Choose scalar questions and scalar or list answers")


def pairs(files, columns, limit):
    """Yield up to 2,048 search records at a time without reading image columns."""
    if len(columns) not in {2, 3}:
        raise ValueError("Choose question, answer and optionally origin")
    prompt, answer, *origin = columns
    for file in files:
        source = pq.ParquetFile(
            file,
            pre_buffer=False,
            thrift_string_size_limit=8388608,
            thrift_container_size_limit=500000,
        )
        limit -= source.metadata.num_rows
        if limit < 0 or source.num_row_groups > 200000:
            raise OverflowError("Search index exceeds row or group budget")
        labels = _names(source.schema_arrow, origin[0] if origin else None)
        for batch in source.iter_batches(
            batch_size=2048, columns=columns, use_threads=False
        ):
            rows = []
            for row in batch.to_pylist():
                key = row[origin[0]] if origin else None
                label = (
                    labels[key] if type(key) is int and 0 <= key < len(labels) else ""
                )
                question = _text(row[prompt])
                values = row[answer]
                answers = [
                    text
                    for value in (values if isinstance(values, list) else [values])
                    if (text := _text(value)).strip()
                ]
                joined = (question + " " + " ".join(answers)).replace("\0", "�").lower()
                rows.append((joined, label, int(not (question.strip() and answers))))
            yield rows
