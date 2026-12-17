# MolaData

Profile numeric columns, text lengths, categories, timestamps and target labels. View the [example report](preview/fraud.html) or use the [JSON result](preview/fraud.json).

From the repository root with Python 3.10+ and Rust installed, run `python -m pip install ./python/moladata`. From this directory use `python -m pip install .`. The library runs independently of MolaModel and MolaBoard.

```python
from moladata import Dataset

transactions = Dataset("transactions.parquet")
p = transactions.profile(target="is_fraud", positive=True, split="split")
p.show()
print(p.labels["rate"])
print(p["amount_usd"]["median"])
p.export("fraud.html")
p.export("fraud.json")
```

Display `p` in a notebook or expand columns in the HTML report. Use `p.columns`, `p.splits` or `p.to_dict()` for downstream code. Calling `profile()` without a target scans all columns. Select `columns=["amount_usd"]` to restrict the scan. Target and split fields are included automatically.

```sh
moladata transactions.csv --target is_fraud --positive true --split split -o profile.html -o profile.json
python examples/fraud.py
```

## Local viewer

Open [the example notebook](examples/local.ipynb) from the examples directory. It uses the two included synthetic datasets and the vision extra. It does not start a report server.

| Where | Command | Result |
| --- | --- | --- |
| Notebook | `report` | Inline tables or the first four sampled vision examples |
| Notebook | `report.inline(start=4, limit=2)` | Vision examples 5 and 6 from the retained sample |
| Notebook | `report.inline(limit=0)` | Vision statistics and issues without images |
| File | `report.export("report.html")` | A self-contained page with the full preview sample |
| Browser | `viewer = report.serve()` | A loopback URL for this snapshot |

Display `viewer` in the notebook or print `viewer.url`. Stop it with `viewer.close()`. You can also start the viewer directly from a data file, image directory or trusted HTML report.

```sh
moladata view transactions.parquet --target is_fraud --positive true
moladata view photos/ --previews 8
moladata view report.html --port 6006
```

The command prints the address and waits for Ctrl+C. It picks a free port by default. The Python standard library serves one snapshot on `127.0.0.1`. Reopen the report to pick up changed data. Other processes on the same machine can read the URL while it runs.

Notebook output uses HTML and CSS only. Run the cell in a notebook that supports interactive HTML controls. Saved or untrusted notebooks can strip styles or inputs. Exports include the Latin Geist font and its SIL Open Font License, plus any selected thumbnails and labels. They work directly from disk. No external scripts, fonts or services are required.

## Inputs

Pass a local CSV, TSV, Parquet, Arrow IPC file or stream, a PyArrow table, record batch or reader, a pandas DataFrame, a two-dimensional NumPy array, or a mapping of column names to values. Use an Arrow reader to stream a source once. Data frames and mappings may require conversion. CSV infers types from the initial block and treats empty fields as nulls. Specify `csv_types={"id": "string"}` to keep leading zeros.

```python
from moladata import Dataset

p = Dataset({"label": [1, 0, None], "comment": ["OK", "Late", ""]}).profile(target="label", positive=1)
assert p.labels["labeled"] == 2
assert p.labels["rate"] == 0.5
assert p["comment"]["median"] == 2
```

## What gets counted

- Full-scan label counts exclude nulls and NaNs. Infinities are invalid. Rates divide by the number of valid labels. A split with no valid labels has a null rate. Omit `positive` for multiclass counts. Target labels use their original types. The CLI parses booleans and numbers as JSON.
- Numeric statistics include the range, mean, population standard deviation and zero count over finite values. Accumulation uses float64. Very large integer bounds remain exact, while their moments and quantiles may lose precision. Decimal statistics use floating point.
- Text statistics measure Unicode code points. Category counts cover at most 256 distinct values of up to 256 characters each. Reports list up to ten most frequent values or omit the list when either bound is exceeded. Labels have a separate limit of 1,024 classes and 128 splits. Exceeding these limits fails the scan.
- Date and timestamp columns report ranges. Unsupported types report their schema and null count. Use the vision options below for image records.

## Cost and reproducibility

Arrow readers iterate batches. The default `batch_size=65536` controls processing rows per batch. CSV blocks, IPC batches and decoder buffers may be larger. Column projection is pushed into the Parquet reader.

By default, each numeric or text column keeps up to 8,192 finite values for quantiles and 24 histogram bins. The seeded reservoir samples across the entire stream. The report records the sample count, actual bin edges and whether it covered every finite observation. Adjust `sample_size`, `bins` and `seed` as needed. Histograms use sample extrema. Full-scan min and max can fall outside those edges.

```sh
python examples/benchmark.py
python examples/stream.py
```

The first benchmark profiles eight in-memory float32 columns. The second generates 1 GiB of Arrow batches and measures peak process memory on Unix. Neither measures disk or network speed.

Review exports before sharing. They may contain file names, labels and frequent text values.

## Images, masks and vision-language data

Install the optional decoder from the workspace root with `python -m pip install './python/moladata[vision]'`. To generate the [Alpine lakes report](preview/alpine.html), run `python python/moladata/examples/alpine.py`. The ten synthetic records deliberately include a misaligned mask and a missing answer.

```python
from moladata import Dataset

# One raster file or a directory of images
images = Dataset("photos/").profile(previews=8)
images.export("photos.html")

# One image and an optional mask or text fields per record
report = Dataset("train.jsonl", name="Trail survey").profile(
    id="id",
    image="photo",
    mask="labels",
    classes={0: "Background", 1: "Trail", 2: "Water"},
    background=0,
    prompt="question",
    answer="answer",
    previews=12,
)
report.show()
print(report.images["channels"])
print(report.masks["classes"])
print(report.language["complete"])
print(report.quality["counts"])
report.export("train.html")
report.export("train.json")
```

A JSONL record could look like this.

```json
{"id":"s1","photo":"images/1.jpg","labels":"masks/1.png","question":"Where is the trail?","answer":"Along the water."}
```

For captions pass `caption="description"` instead of prompt and answer. For chat use `messages="messages"` with a list of role/content objects. Text blocks are joined. User and assistant messages should alternate, ending on an answer. Missing or blank responses are flagged. Language statistics measure nonempty text after trimming, in Unicode code points. A complete pair requires a readable image and structurally complete text. The check cannot determine whether an answer is factually correct. It is independent of mask quality.

```sh
moladata train.jsonl --image photo --mask labels --background 0 --id id \
  --classes '{"0":"Background","1":"Trail","2":"Water"}' \
  --prompt question --answer answer --previews 12 -o train.html -o train.json
```

**Input and scope**

- Use local paths, encoded bytes, Pillow images or NumPy arrays. Record iterators, column mappings, JSONL, CSV, Arrow and Parquet are supported. Pass `image="image"` explicitly for image-only tabular records. Paths must resolve under the manifest directory, the image directory, or the `root` you supply. In-memory records default to the current working directory. Remote URLs are never fetched.
- Each readable single-frame JPEG, PNG, GIF, BMP, TIFF or WebP contributes dimensions, orientation, format, color mode, RGB mean and population standard deviation. Brightness counts use 32 bins of (77R + 150G + 29B) / 256. All decoded pixels contribute equally after conversion to 8-bit RGB. Alpha is discarded. Images over `max_pixels` (40 million by default) are flagged. Use isolated decoding for untrusted files.
- Semantic masks must contain one unsigned class ID per pixel, up to 65535. Palette indices are preserved. RGB color maps, polygons and instance encodings need conversion first. EXIF orientation is applied to both rasters. Full-resolution pixel counts use only readable, dimension-matched pairs. Unlisted IDs are flagged when a class map is supplied. They remain in the denominator. Set `background` to detect empty masks. Class names and colors are display aids.
- Rust accumulates channel statistics and class counts. Python and Pillow handle file access, decoding, pairing and rendering. The profiler scans records once. Medians use up to `sample_size` values. Inputs and previews can dominate memory. The [benchmark](examples/vision_benchmark.py) uses in-memory arrays and excludes file decoding and preview export.

**Reports**

The Python API and export command omit thumbnails by default. The explicit `moladata view` command samples up to 12 vision examples unless you pass `--previews 0`. Set `previews` from 1 to 64 to retain a seeded sample of records, including failures. HTML embeds thumbnails, up to 12 messages per example and up to 1,500 characters per message. Open the standalone file to use the opacity slider. JSON excludes image and conversation content but can include identifiers, class names and the first 100 flagged rows. Review exports before sharing.

In Examples, select a thumbnail or use the arrow controls. Choose Original, Overlay or Mask to compare annotations. Overlay and Mask require an aligned annotation. In standalone and served reports, click a sampled record in Issues to open its preview. Statistics cover the full scan unless marked as sampled.
