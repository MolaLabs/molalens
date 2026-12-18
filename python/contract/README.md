# Saved reports

Use the contract package in a service that only reads saved reports and indexes.
It shares the schema, query, partition and interface code with MolaLens.
Compatibility runs in WebAssembly with no access to the original files.

From the repository root, run `python -m pip install ./python/contract`.

```python
import json
from pathlib import Path
from molalens_contract import check

model = json.loads(Path("model.json").read_text())
dataset = json.loads(Path("dataset.json").read_text())
print(check(model, dataset)["status"])
```

Build with `python -m build --wheel python/contract` from the complete checkout.
After changing the Rust reader, run `(cd wasm && npm ci && npm run build)`
and copy `wasm/dist/reader.wasm` to `python/contract/molalens_contract/lens_reader.wasm`.
Run `python -m pytest python/contract/tests` with the new wheel installed.
