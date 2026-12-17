# Dataset inspection

Inspect a CSV file and save its samples and columns for paging.

```python
import molalens as lens
from molalens.index import export_paths, page

report = lens.inspect("train.csv", output="train-index", seed=42, limit=1000)
print(report["coverage"]["sample"])
window = page("train-index", "examples", q="ticket", limit=20)
if window["next"]:
    more = page("train-index", q="ticket", revision=window["revision"],
                cursor=window["next"], limit=20)
```

Assign column roles by exact field name when an inferred choice is wrong.

```python
report = lens.inspect(
    "train.csv",
    roles={"label": "outcome", "split": "phase", "id": "record_key"},
    output="train-index",
)
print(report["spec"]["inferred"])
print(report["settings"]["roles"])
```

Lens applies valid assignments before computing classes, split counts, duplicate hashes and leakage checks. The index keeps stable sample IDs based on path and locator. Unknown columns and conflicting assignments produce warnings and leave the affected roles at their defaults. Only applied assignments appear in `settings.roles`.

Use `full=True` to scan all records. CSV, TSV and JSONL use prefixes. Parquet samples prefixes from shuffled row groups. Image folders sample paths without replacement. Missing values and nonfinite numbers have separate counts. Lengths count Unicode code points in message content, excluding role names and separators. Histograms use half-open bins except the inclusive upper bound of the last bin. Quantiles and distributions state how many values entered the Rust reservoir.

The Rust reader identifies top-level Parquet fields, including nested chat lists. The bounded prefix reader checks each complete JSONL record. A malformed record fails identification. An unfinished record at a read boundary contributes no counts. The browser and native batch reader use the same Rust text checks and ImageFolder split rules.

The Rust reader counts each class and issue once per record. Instance counts include repeated annotations. Split leakage requires at least two observed splits, and a passing duplicate check requires hashes for every record. A sampled check can identify a failure. Without complete evidence, the absence of a match stays unknown.

The report shows the first 256 classes in name order. Query `classes` for the rest. The accumulator accepts up to 100,000 classes, 1,024 splits and one million nonempty class and split combinations. Stored class and split keys share a 32 MiB budget. When the measured values exceed the column reservoir, Lens counts the histogram bins again over the indexed rows. Percentiles remain estimates.

An index contains a SQLite query database and Zstandard-compressed Parquet partitions. Each revision has a unique directory. A successful build replaces the current pointer. Keep the revision from the first page when loading subsequent windows. The cursor must use the same search, filters and order. The collections are examples, columns, classes, files and layers. Use a private local output directory outside your source. The index contains the inspected values. Review the content before sharing it.

Each sample ID hashes its exact relative path and locator. Row locators use zero-based row offsets within a shard and include the Parquet row group when available. Image hashes cover the complete encoded bytes. Structured equality hashes UTF-8 compact JSON with sorted object keys, preserving list order and excluding the split field. Null is distinct from an empty string. Binary values are base64 objects. Nonfinite numbers are tagged by name. Dates and decimals are strings. Compare the same schema and settings.

```python
report = lens.inspect("images", output="image-index", full=True)
with open("leaks.csv", "w", newline="") as stream:
    export_paths("image-index", stream)
```

COCO boxes use oriented pixel coordinates from the top left. The annotations partition preserves extra fields as JSON. PNG masks under masks/ match images by path, with a unique stem as fallback. The JPEG, PNG, GIF, TIFF, BMP and WebP decoder limits each image to 32 MiB and 20 million pixels. The image archive reader works in place on ZIP members. Folder inventory is currently bounded to 100,000 files.

## Reading a large table over ranges

For a single CSV, TSV, JSONL or Parquet file above 48 MiB, `inspect_ranges` streams a full scan in blocks of at most 4 MiB. The source must fit the read and request budgets. Repeated reads count toward both. Use normal output for local searches. The profiler uses `transfer_only=True` to skip duplicate search text in its temporary index and rebuild it on the server.

```python
from pathlib import Path
from types import SimpleNamespace
from molalens.ranges import inspect_ranges

file = Path("rows.csv")
with file.open("rb") as stream:
    def read(index, start, length):
        stream.seek(start)
        return stream.read(length)

    report = inspect_ranges(
        [file.name], [SimpleNamespace(size=file.stat().st_size)], read,
        budget=64 * 1024**2, requests=128, full=True, output="rows-index",
    )
```

## Trusted adapters

Save this as `records.py` and run `lens inspect notes/ --adapter records.py`. A module path such as `my_project.notes:records` works too. Selecting an adapter executes Python with your account's permissions. Lens never imports a discovered adapter automatically.

```python
import molalens as lens

@lens.adapter(spec={"label": "topic"})
def records(root):
    for path in sorted(root.glob("*/*.txt")):
        yield {"path": path.relative_to(root).as_posix(), "topic": path.parent.name,
               "text": path.read_text(encoding="utf-8")}
```

Yield one mapping per sample with consistent fields. An optional path must be relative to the selected source. No source file is copied.
