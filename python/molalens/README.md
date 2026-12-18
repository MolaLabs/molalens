# Inspect files locally

Install all three wheels from the same release directory. The Python distribution is named `mola-lens`. Import it as `molalens`. Its two native dependencies supply the compiled readers and statistics.

```sh
python -m pip install --find-links dist mola-lens==0.1.0
lens inspect train.parquet
lens inspect train.parquet amount --json
lens inspect weights.safetensors encoder
lens diff before.safetensors after.safetensors --json
lens check classifier.onnx train.parquet --json
lens report train.parquet classifier.onnx -o report.html
lens view train.parquet classifier.onnx
```

```python
import molalens as lens

metadata = lens.probe("train.parquet")
print(metadata["coverage"]["identify"])
data = lens.inspect("train.parquet", limit=500, seed=7, output="train-index")
model = lens.inspect("classifier.onnx")
print(lens.check(model, data)["checks"])
print(lens.diff("before.safetensors", "after.safetensors")["layers"])
lens.report(data, model, output="report.html", examples=10)
lens.view("train.parquet", "classifier.onnx")
```

For MolaBoard row comparisons install `mola-lens[comparison]`. Give Lens every original table in a version. The output contains one sorted 64-bit hash per row, including duplicates. Mixed media return `None`.

```python
from molalens import row_hashes

rows = row_hashes(["train.parquet", "test.parquet"], "rows.bin")
```

Install `mola-lens[media]` for audio, video and point cloud profiling with `molalens.media.profile(reader)`. The registry profiler provides the bounded reader and controls whether previews are included.

Input paths name local files or directories. A probe reads at most 4 MiB in 64 requests. Read `coverage` before using a measurement. The sample and the distribution reservoir can differ. Use `--full` for all records or `full=True` from Python. A full scan can read the entire source. Interrupt with Ctrl+C. For datasets, pass a `cancel()` callback returning true or a `progress(processed, total)` callback. Only completed index revisions become current.

Check returns 1 for a failed check, 0 otherwise. Read the status in the result to distinguish warnings and unknowns from passes. Invalid input or an inspection error returns 2. Interruption returns 130. With `--json`, errors go to standard error. Pickles are inspected without loading objects. Only select a Python adapter you trust.

Run `lens view --root .` to browse the current directory on loopback. Keep the tokenized address private. Save writes `workspace.lens` under the root. Reopen with `lens view workspace.lens`. A changed fingerprint warns on reopen. A bounded metadata fingerprint does not prove complete file equality. Use a fresh directory for a second workspace. The HTML export contains real example values unless you select zero examples. Review it before sharing.

See [datasets](DATASETS.md) for indexing, adapters, masks and row equality. See [models](MODELS.md) for tensor storage and comparison limits.

## Build from a checkout

Use a Rust toolchain with rustfmt, Node with npm, and a fresh virtual environment. From the repository root run the same steps on each target.

```sh
python -m pip install maturin build ruff
scripts/build-wheels.sh
python -m pip install --find-links dist mola-lens==0.1.0
python -m pip install onnx safetensors torch pytest
python fixtures/generate.py
python -m pytest -q python/molalens/tests
```

| Target | Python | Output |
| --- | --- | --- |
| macOS arm64 | CPython 3.12 | Two native wheels and one pure Python wheel |
| Linux arm64 | CPython 3.12 | Native wheels in the profiler build stage and a pure Python wheel |

These are the locally tested targets. Run the build separately with each Python interpreter and architecture you distribute. The Python package requires Python 3.10 or later. No runtime Node or Rust installation is needed.

In the local viewer, open **Spec** and select **Change** to edit the label, split, ID or model interface. Confirm, then save the workspace. Lens reuses these choices when reopening an unchanged source. It keeps the original measured counts. A changed label takes effect in compatibility checks. Reopening a changed source clears its confirmations.

When combining completed registry partitions, Lens counts duplicates by full content hash and tracks distinct splits. Lens streams groups of up to 512 hashes from the local SQLite index. The registry checkpoints aggregate counts and split fingerprints with each completed partition. If any record lacks a complete hash, global equality checks stay unknown.
