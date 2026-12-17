# @mola/lens-viewer

Render a saved Lens v1 report or download an interactive HTML file.

```tsx
import { LensViewer, validateReport, exportReport } from '@mola/lens-viewer';
import '@mola/lens-viewer/style.css';

const report = validateReport(JSON.parse(saved));
const view = <LensViewer report={report} onFile={(path) => openFile(path)} />;
const html = exportReport(report);
```

By default, search covers the examples in the report. Pass a `page(query, signal)` callback to query a pinned index. The host checks access before returning rows. Use `onStateChange` and `initialState` to restore the current selection on return. The export dialog reviews example inclusion and file size.

Run `npm ci && npm run build` from this folder before building the Python wheel. The build emits the ESM package in `dist` and the single-file app in `python/molalens/molalens/assets`. React and Geist notices ship beside each build. To run `npm test`, install a local Lens environment at `../.venv`, generate the fixtures, and install Chromium with Playwright or set `CHROMIUM` to an installed executable.

Use `registerViewer('audio', Component)` for a host-specific modality. Components receive the same report and callbacks as the built-in views. Include the registration in the app build for offline use.
