# Browser identification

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
