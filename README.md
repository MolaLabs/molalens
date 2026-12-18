# MolaLens

Explore datasets, inspect model weights and explain predictions locally. MolaLens combines MolaData and MolaModel in one Python import. Both use a shared Rust workspace.

Start with [the Lens CLI and Python API](python/molalens/README.md). Run `lens view` to browse local files or `lens report train.parquet -o train.html` to write a standalone report.

Try the [local explorer](explorer/README.md) with Python 3.10 or later. Run `python3 explorer/server.py` from the checkout and open [localhost](http://127.0.0.1:4135/). The bundled examples work offline without installing any packages.

## Python

| Package | Start here | Example output |
| --- | --- | --- |
| `moladata` | [Data guide](python/moladata/README.md) | [Synthetic transactions](python/moladata/preview/fraud.html) and [Alpine lakes](python/moladata/preview/alpine.html) |
| `molamodel` | [Model guide](python/molamodel/README.md) | [Contributions](python/molamodel/preview/example.html) and [Grad-CAM](python/molamodel/preview/vision.html) |
| `mola-lens` | [CLI, inspection, checks and exports](python/molalens/README.md) | `lens view` |

Local alpha. From this workspace, with Rust and Python 3.10+ installed, choose either package or install all three together.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./python/moladata
# Or install both with the convenience import
python -m pip install ./python/moladata './python/molamodel[tabular]' ./python/molalens
```

```python
from molalens import Dataset, Model

profile = Dataset("transactions.parquet").profile(target="is_fraud", positive=True)
profile.show()
profile.export("profile.html")

# With an existing fitted estimator and one input row
Model(classifier).explain(row, target=True).show()
```

For services that check saved reports without the file readers, see [mola-lens-contract](python/contract/README.md).

## Vision profiles

Install the optional image decoder with `python -m pip install './python/moladata[vision]'`. Run `python python/moladata/examples/alpine.py` for an offline example with image, mask and text annotations. See the [vision guide](python/moladata/README.md#images-masks-and-vision-language-data).

Display `report` in a notebook, open an exported HTML file offline, or run `moladata view transactions.parquet`. The [example notebook](python/moladata/examples/local.ipynb) uses synthetic data. See [local viewer modes](python/moladata/README.md#local-viewer).

## Model reports

Explore [Qwen3-0.6B](python/molamodel/preview/qwen.html) by decoder layer or [attention head](python/molamodel/preview/qwen-heads.html#layer=20&head=13). Run the [point cloud, video and audio notebook](python/molamodel/examples/modalities.ipynb) for three local classifiers trained on generated data.

Open the [classifier graph and Grad-CAM](python/molamodel/preview/planets.html) or [transformer token effects](python/molamodel/preview/transformer.html). Run the [notebook](python/molamodel/examples/local.ipynb) with the torch extra, or use `molamodel view python/molamodel/preview/planets.html`. See the [model viewer guide](python/molamodel/README.md#local-viewer).

## Workspace

- [mola-core](crates/mola-core/src/lib.rs) computes and merges finite counts, zeros, nonfinite counts, ranges, population moments and L2 norms. It has no Python or framework dependencies.
- [mola-data](crates/mola-data/src/lib.rs) maintains a seeded reservoir alongside full-stream moments and computes image channel statistics and mask class counts. The Python adapter handles Arrow readers, grouping, histograms, quantiles and reports.
- [mola-model](crates/mola-model/src/lib.rs) compares aligned weight buffers. The Python adapter integrates with ML frameworks. It requires no data profiler or Arrow installation.
- Each native wheel links its own copy of the Rust code. The optional `molalens` package depends on both wheels.

For development, build from the workspace. The Python package folders depend on the sibling Rust crates. Install the extras used by the tests.

```sh
python -m pip install './python/moladata[test]' './python/molamodel[torch,tabular,transformers,files,test]' ./python/molalens
cargo test --workspace
cargo clippy --workspace --release -- -D warnings
python -m pytest -q python/moladata/tests python/molamodel/tests explorer/test_explorer.py
python python/moladata/examples/benchmark.py
python python/moladata/examples/stream.py
```

The Alpine and transaction reports use synthetic data. No app, registry or network service is required to generate them.

## License

MolaLens is licensed under the [Apache License 2.0](LICENSE).

The explorer includes [React](explorer/dist/LICENSE-react), [React DOM](explorer/dist/LICENSE-react-dom), [Scheduler](explorer/dist/LICENSE-scheduler) and [Heroicons](explorer/dist/LICENSE-heroicons) under the MIT license. [Geist](explorer/dist/OFL.txt) uses the SIL Open Font License. The [photo examples](python/moladata/preview/photos.html) credit the photographers and come from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html).
