# Inspect weights

Pass a file to measure a checkpoint. Pass the model folder to include its configuration, tokenizer, shard map or external ONNX tensors.

```sh
python fixtures/generate.py
lens inspect fixtures/inputs/before.safetensors layer
lens inspect fixtures/inputs/hf --json
lens diff fixtures/inputs/before.safetensors fixtures/inputs/after.safetensors --json
lens check fixtures/inputs/tiny.onnx fixtures/inputs/classes --json
```

```python
import molalens as lens
from molalens.index import page

report = lens.inspect("fixtures/inputs/hf", output="weights-index")
print(report["spec"]["declared"])
print(report["coverage"]["values"])
print(page("weights-index", "layers", sort="params", descending=True, limit=10))
```

The Rust probe reads metadata without loading model code. Pickle inspection records supported opcodes, class references, pipeline steps and tensor storage. A class reference alone does not establish a model's behavior. Unknown opcodes stop the reader. A partial checkpoint cannot establish whether a tensor was added or removed.

The native extension and browser share `lens_reader::checkpoint` for tensor shapes, storage offsets, strides and lengths. Both can measure uncompressed little-endian Torch ZIP data, supported legacy Torch storage, raw ONNX tensors, safetensors and supported GGUF numeric encodings. Browser measurement and comparison are explicit operations on individual files. Each operation allows 48 MiB and 2,048 requests for values after the metadata probe.

The reader checks Torch storage names against local ZIP headers, including entries beyond the initial probe. It rejects encrypted or compressed storage, mismatched sizes and unsupported byte order. Strided views use a bounded storage span of at most 16 MiB. Overlapping strides remain unavailable. Unsupported encodings keep the tensor's name and shape when available.

Select the model folder in Python to inspect external ONNX weights. Lens rejects absolute paths, parent traversal and symlinks. ONNX weights stored only in typed repeated fields remain unavailable. Browser inspection never opens an external path.

The native extension and browser use `lens_reader::metrics` for element decoding, seeded range selection, distribution summaries and checkpoint alignment. Each call processes at most 65,536 values. Statistics keep a reservoir of at most 16,384 finite values. Checkpoint distance retains only the running norms and pair counts. Both runtimes read blocks through their host's file or range transport.

The default scan measures up to 512 layers. Above 16,384 elements it chooses a seeded block from each of 16 equal ranges. With `full=True` the scan visits every value in each readable layer. The finite count, zero count, mean, population standard deviation and extrema describe the measured values. Histograms and linearly interpolated percentiles use the seeded reservoir. Each layer reports both coverages. The signed difference of corresponding tensor values is measured in float64. Relative L2 divides the Euclidean norm of that difference by the old tensor's norm. Two zero tensors give zero. A zero reference with a nonzero replacement has no finite relative distance. Nonfinite pairs make the result partial.

For references larger than the staging budget (at most 48 MiB), `inspect_ranges` reads safetensors, inline ONNX and GGUF weights directly from the selected objects. A Hugging Face model can include configuration, a tokenizer and an index mapping tensor names to safetensors shards. Each JSON metadata file is limited to 8 MiB. Every referenced shard must belong to the supplied inventory. Lens reads GGUF metadata from the first 2 MiB. It measures F16, BF16 and F32 tensors and reports unsupported quantized values as unavailable.

Headers and weights share one byte and request budget across all files. Lens skips a layer whose sample cannot fit. A smaller layer may still fit. Read `coverage.values` for the measured count and `structure.layers[].reason` for a skipped layer.

In local sparse-file tests on 8 GiB inputs, the two-shard Hugging Face model used 25 reads totaling 65,962 bytes. The GGUF model used 18 reads totaling 2,162,704 bytes. The range and local readers returned identical structures, stats, specs, checks, coverage, warnings and probe hashes. Both tests sampled weights. Neither read the entire model.

`lens.check` accepts paths or reports. It compares available modality, dimensions, features, class mappings and tokenizer IDs. Confirmed fields override declarations and inference. Observed class names do not establish output order. A tokenizer whose IDs fit the embedding table still needs evidence for the dataset's token IDs. Missing evidence stays unknown.

```sh
cargo test -p lens-reader checkpoint
cargo test -p lens-reader metrics
PYTHONPATH=python/molalens python -m pytest -q python/molalens/tests/test_models.py
```

Fixture generation uses Pillow, PyArrow, ONNX and safetensors. Install Torch to generate both checkpoint formats. The tests skip fixture cases whose files have not been generated.
