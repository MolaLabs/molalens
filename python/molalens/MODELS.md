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

The value reader accepts uncompressed little-endian Torch ZIP storage, supported legacy Torch storage, raw ONNX tensors, safetensors and supported GGUF numeric encodings. Select the folder explicitly for external ONNX data. Lens rejects absolute paths, parent traversal and symlinks. Unsupported encodings keep the tensor's name and shape when available. Strided reads require a storage span at most 16 MiB and no expansion beyond that span.

The default scan measures up to 512 layers. Above 16,384 elements it chooses a seeded block from each of 16 equal ranges. With `full=True` the scan visits every value in each readable layer. The finite count, zero count, mean, population standard deviation and extrema describe the measured values. Histograms and linearly interpolated percentiles use a seeded reservoir of at most 16,384 finite values. Each layer reports both coverages. The signed difference of corresponding tensor values is measured in float64. Relative L2 divides the Euclidean norm of that difference by the old tensor's norm. Two zero tensors give zero. A zero reference with a nonzero replacement has no finite relative distance. Nonfinite pairs make the result partial.

For a single safetensors reference larger than 48 MiB, the range reader probes the header and measures weights directly from the selected object. Each layer uses the same offsets, seed and statistics as local inspection. Lens skips a layer when its sample cannot fit the remaining byte or request budget. A smaller layer may still fit. Read `coverage.values` for the measured count and `structure.layers[].reason` for a skipped layer.

`lens.check` accepts paths or reports. It compares available modality, dimensions, features, class mappings and tokenizer IDs. Confirmed fields override declarations and inference. Observed class names do not establish output order. A tokenizer whose IDs fit the embedding table still needs evidence for the dataset's token IDs. Missing evidence stays unknown.

```sh
PYTHONPATH=python/molalens python -m pytest -q python/molalens/tests/test_models.py
```

Fixture generation uses Pillow, PyArrow, ONNX and safetensors. Install Torch to generate both checkpoint formats. The tests skip fixture cases whose files have not been generated.
