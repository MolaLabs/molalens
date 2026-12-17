# Browser inspection

Build the WebAssembly package from the same workspace as the Python wheels.

```sh
rustup target add wasm32-unknown-unknown
npm ci
npm run build
npm pack
node test.mjs
```

Generate `../fixtures/inputs` and install the matching Python wheels first. Set `CHROMIUM` to a local Chromium executable or install the browser for Playwright. Pass a path to the benchmark as the first argument of `test.mjs`. Generate the sparse file with `python ../fixtures/benchmark.py /path/to/10gb.parquet` on a sparse-capable filesystem.

```ts
import {identify} from '@mola/lens-wasm'
import worker from '@mola/lens-wasm/worker.js?worker&url'
import wasm from '@mola/lens-wasm/reader.wasm?url'

const controller = new AbortController()
const sources = Array.from(input.files, file => ({
  file, path: file.webkitRelativePath || file.name,
}))
const report = await identify(sources, {worker, wasm}, controller.signal)
console.log(report.structure, report.coverage.identify)
```

Vite resolves both asset URLs relative to the application base. The worker reads local file slices and terminates on completion, cancellation or error. Invoke `controller.abort()` to cancel. A host may pass `onMemory(bytes)` to measure the WebAssembly linear memory high-water mark. This excludes browser and worker JavaScript overhead. Keep provisional results local until the user confirms publication.

Call `measure` or `diff` explicitly to read values from safetensors, GGUF, Torch ZIP, legacy Torch and ONNX checkpoints with supported inline tensors. Identification never triggers these reads. Each operation has a 48 MiB value budget and at most 2,048 value reads. A layer too large for full comparison stays unknown. Use `lens diff` locally for larger comparisons. Select a model folder in native Lens to resolve external ONNX weights. An unsupported encoding or storage layout leaves the layer values unavailable.

```ts
import {check, diff, measure} from '@mola/lens-wasm'

const assets = {worker, wasm}
const layers = await measure(sources[0], assets, controller.signal, 42)
const changes = await diff(sources[0], sources[1], assets, controller.signal)
const result = await check(modelReport, datasetReport, assets, controller.signal)
```

For CSV, TSV and JSONL, `report.structure.prefix` describes the records parsed during identification. Check `prefix.complete` before using its split list or text counts as file totals. `prefix.text.affected` counts records by issue, including empty turns. A partial trailing record is excluded. For image folders, `report.spec.inferred.splits` comes from relative directory names.

Compatibility takes two saved reports. It sends only their interface evidence to Rust. Confirmed fields take precedence over declared, measured and inferred fields. A pass requires evidence for each applicable check.
