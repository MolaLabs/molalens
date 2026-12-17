# MolaLens explorer

A local library of dataset profiles, model graphs and prediction explanations. Run `python3 server.py` from this directory and open [the workspace](http://127.0.0.1:4135/). Python 3.10 or later is enough to browse the bundled examples. The compiled UI, fonts and example measurements are included.

## Try it

- In Qwen3-0.6B, select layer 20, head 13 and the last token. The weight on Italy is 95.31% for this input. Open the graph at that layer, then search Weights for `layers.20.self_attn`. The weight scan covers 310 tensors. Attention is a diagnostic for one prompt.
- In Card transactions, compare versions 2 and 1. Select Test, then true. Set Predictions to False negative. The example set contains every positive test row plus evenly spaced rows. Use the profile for population statistics. The classifier uses balanced class weights. Its score is uncalibrated. The baseline and three feature contributions sum to the decision logit.
- In Alpine lakes, switch to Examples, adjust the mask opacity and select a class. Issues only finds the mismatched mask and the missing answer.
- Open Chair scan, Chime sequence or Meteor tracks, then View model. A positive change means the target score fell when that part of the input was replaced with zeros. The model runs use the original tensors. Media previews can be resampled or compressed.

The Qwen checkpoint was loaded locally. All other examples are generated data and small locally trained classifiers. The archive contains reports and previews, with no model checkpoint.

## Import

Use the Python environment with the local MolaData and MolaModel packages installed. From the repository root, install the optional readers with `python -m pip install './python/moladata[vision]' './python/molamodel[files]'`. Install FFmpeg with ffprobe to import MP4. Restart the server in that environment.

Import a CSV, TSV, Arrow IPC, Parquet, PNG, JPEG, XYZ, PCM WAV, MP4, SafeTensors, ONNX, Mola attention NPZ or schema 1 report. Choose a target column and optionally a positive label and split. Use JSON for typed labels, such as `true` or `1`. Reuse an entry name to add a local revision. The same bytes and options reopen the saved report. An unsuccessful import leaves previous reports intact.

Imports run one at a time in a local child process with a 100-second timeout. The file limit is 128 MiB. JSON reports are limited to 16 MiB. Uploaded source files are temporary. Saved reports can contain labels and frequent strings. Example rows and raw media previews are opt-in. JSON imports retain whatever was already in the file. The server binds to loopback and has no authentication. Use a private library directory on a trusted machine. Other processes on that machine can read the reports.

XYZ uses the first three whitespace-separated coordinates. The display samples at most 20,000 points. WAV statistics cover every channel. Playback mixes the first 30 seconds to mono. MP4 shows up to 48 sampled frames from the first 30 seconds. Float16, float32 and float64 SafeTensors files get numeric scans. Other encodings get stored metadata. ONNX reads the declared graph with external tensor loading disabled.

## Add a Python run

From this directory, pass the results of a trusted local run to `record.save`. Refresh the browser to see the entry. Use `--library PATH` on the server and `library=PATH` in Python to keep separate libraries.

```python
from moladata import Dataset
from molamodel import MolaModel
from record import save

save("Transactions", Dataset("train.csv").profile(target="is_fraud", positive=True))
model = MolaModel(net)
save("Classifier", model.graph(x), model.architecture(), model.weights(bins=32))
```

For vision profiles pass `examples=True` to save retained previews. Model views embed inputs when they were requested during explanation. The download menu includes the interactive HTML for model runs. NPZ preserves the numeric values and indices without prompt text.

## Development

Run `npm ci`, `npm test` and `npm run build` in this directory to test and rebuild the UI. Run `python -m pytest -q test_explorer.py` with the Python test dependencies installed. The seed scripts use intermediate model outputs from the original workspace. The included examples are ready to open.

## MolaBoard

Export a report with `profile.export("mola.json")` or `model.weights(bins=32).export("mola.json")`. Include it at the root of a version when publishing to a MolaBoard installation with Explore enabled. The local explorer does not upload data.
