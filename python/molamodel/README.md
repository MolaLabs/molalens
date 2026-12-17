# MolaModel

Wrap an existing model, inspect its weights and explain a prediction. Reports work in terminals and notebooks. Export HTML for people and JSON for code.

Local alpha. The source build needs Rust, Cargo and Python 3.10 or later. Tested on macOS arm64 with Python 3.12 and CPU models.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[torch,tabular,transformers,files,test]'
python examples/quickstart.py
python examples/vision.py
```

Open `example.html` and `vision.html`. Both examples generate their own training data. The same reports are in [preview](preview/). For a smaller install choose the extras you need, for example `python -m pip install '.[torch]'`. Install your own framework dependencies for XGBoost and LightGBM.

## Local viewer

Open the [planet classifier](preview/planets.html), [transformer](preview/transformer.html) or [feature contributions](preview/example.html). Run `python examples/planets.py` with the torch extra or `python examples/transformer.py` with the transformers extra to regenerate the first two. Both train small models on synthetic inputs without downloads.

In [the notebook](examples/local.ipynb), run the cells from the examples directory. For an existing PyTorch image classifier, use one floating-point input with a batch dimension.

```python
from pathlib import Path
from molamodel import MolaModel, html

m = MolaModel(model)
graph = m.graph(image)
weights = m.weights(bins=24)
cam = m.explain(image, target=1, method="gradcam", include_input=True)
check = cam.validate()
graph.inline(m.architecture(), weights, cam, check)
```

Select a node for its inputs, outputs, shapes and tensors. Include a weights report from the same model for histograms. Hover over a bar for its range and count. The Grad-CAM tab switches between the input, overlay and attribution. Notebook output uses HTML and CSS only. Some notebook clients strip form controls and styles from untrusted output.

```python
Path("review.html").write_text(html(graph, weights, cam, check), encoding="utf-8")
viewer = graph.serve(weights, cam, check)
print(viewer.url)
# When finished
viewer.close()
```

The standalone file works offline and adds layer search, zoom and overlay opacity. Press Enter in the search field to advance through matches. The optional server serves one snapshot on `127.0.0.1`. Other local processes can read the URL while it runs. From a terminal, open a trusted report or inspect an ONNX or SafeTensors file. Stop with Ctrl+C.

```sh
molamodel view review.html
molamodel view model.onnx --port 6006
```

`m.graph()` runs PyTorch FX symbolic tracing in evaluation mode. Passing sample inputs also runs the traced graph for shapes. Use a trusted model. Custom forward code can have side effects. For models with unsupported control flow, use `m.architecture()` to inspect declared modules without running the model. ONNX shows top-level dependencies. SafeTensors files store weights only.

### Large graphs

Open [Qwen3-0.6B](preview/qwen.html) and select layer 17. Open **Self-attention** with the node chevron. Use the previous and next layer buttons to compare the same projection across blocks. Search for `q_proj` or `model.layers.27.self_attn.q_proj`. Enter advances through matches and Shift+Enter moves back. Use the breadcrumbs to move up.

For a transformer, install the transformers extra. Run `python examples/qwen.py` with Qwen3-0.6B already in the local Hugging Face cache. For a model already in memory, use representative inputs.

```python
graph = MolaModel(model).graph(input_ids, backend="export")
graph.export("transformer.html")
```

The export backend uses PyTorch's non-strict export in evaluation mode. The graph describes the supplied input shapes and options. Control flow and attention implementations can change the captured operations. The example uses eager attention with the KV cache disabled. Parameters and buffers appear as tensor metadata on their consumers. The report omits their values and input token IDs.

Above 200 nodes, the browser groups consecutive operations by module path. Unscoped runs are grouped by index. The canvas draws one level at a time. Select a node for its inputs and outputs, including dependencies outside the current group. The browser address records the selection for the first large graph. Use that address with the same report.

Above 80 nodes, notebooks show a script-free expandable outline. Notebook tables show up to 80 rows. The complete result stays in Python and JSON. HTML embeds the Geist Latin font under the SIL Open Font License.

## Explain a prediction

```python
from molamodel import MolaModel

m = MolaModel(model)
m.summary().show()
m.capabilities().show()
result = m.explain(example, target=1)
result.show()
result.export("explanation.html")
result.export("explanation.json")
```

Pass a single numeric row in fitted feature order or one floating PyTorch input with a leading batch dimension. For classifiers, use the fitted class label in scikit-learn and the output index or configured label in PyTorch. The default assumes a single-label classifier or scalar regression. For other tasks specify the score.

```python
contrast = lambda out: out[:, 3] - out[:, 1]
result = m.explain(image, target=contrast, method="gradcam", layer="layer4")
result.validate().show()
```

In a notebook, display `result` directly. Read `result.rows` for the table, `result.details` for context and `result.values` for method-specific arrays. Feature effects are sorted by magnitude in the table and stay in input order in the array. Terminal views show up to 20 rows and HTML shows up to 500. JSON preserves all rows and replaces nonfinite numbers with null.

```python
from pathlib import Path
from molamodel import html

Path("review.html").write_text(html(m.summary(), result), encoding="utf-8")
```

The library writes local files only when requested. A supplied model or callable runs as your Python code. Review exports before sharing. Text, labels and example identifiers can be sensitive. Image previews require `include_input=True`. They show RGB in model coordinates or the mean for other channel counts. Values outside [0, 1] are rescaled for display. Signed maps sum channel effects or average repeated occlusion scores. Maps are scaled independently and downsampled above 640 pixels per side. Optional input previews are excluded from JSON.

## Choose a method

| Input | Default | Other options |
| --- | --- | --- |
| Linear estimator | `linear` contributions in score units | Pass a meaningful `baseline` in the fitted feature space |
| Supported tree estimator | `treeshap` | `interactions` for feature pairs, `m.decision_path(row)` for a single sklearn tree |
| Numeric prediction callable | `ablation` | `lime` fits a weighted local ridge model on binary masks. `kernelshap` accepts a background matrix |
| Convolutional image model | `gradcam` on the last convolution | `gradcam++`, `guided_gradcam`, `layercam`, `scorecam`, `eigencam`, `occlusion` |
| Other images and models declaring patch size | `occlusion` | Specify `layer` and a compatible `reshape` for patch-token CAM |
| Other floating PyTorch tensors | `integrated_gradients` | `saliency`, `input_x_gradient`, `smoothgrad`, `deeplift`, `guided_backprop`, grouped `ablation` |
| Text with tokenizer | Token masking or deletion | `embedding_ig`, phrase, sentence or passage deletion |

`capabilities()` lists candidate methods and prerequisites. Some architectures need explicit layers, preprocessing or a custom score. Captum supplies gradient methods and SHAP supplies tree and kernel explanations. DeepLIFT and guided methods need compatible modules and tensor outputs. Eigen-CAM is class independent.

For additive methods, `result.validate()` reports the score minus the baseline and summed contributions. For LIME, also inspect the weighted fit. For supported maps the check measures the effect of deleting the top tenth by magnitude against five random masks of the same size. This can fail even for an attractive map. Repeat across examples and references. Zero replacement may be unrealistic. Attention, similarity and perturbation effects do not establish causality.

## Tabular data

```python
m.feature_importance(test, labels, metric="accuracy").show()
m.feature_importance(test, labels, groups={"location": [0, 1]}).show()
m.aggregate(test[:20], target=1).show()
curves = m.dependence(test, 0, target=1)
individual_curves = curves.values
m.counterfactual(row, test, target=0, locked=[1], generate=256, valid=lambda x: x[0] >= 0).show()
```

Use a held-out sample for permutation importance. Group members share a permutation. Counterfactuals are observed rows by default. Optional random edits mix a row with candidate values. The estimator verifies the requested label. Reported alternatives minimize scaled absolute distance within the searched set. Define validity rules for dependent fields.

## Text and multimodal inputs

```python
lm = MolaModel(model, tokenizer=tokenizer)
lm.explain(prompt, continuation=" Paris", group_by="sentence").show()
lm.explain(prompt, continuation=" Paris", spans=[(0, 5)]).show()
lm.explain([passage_a, passage_b], continuation=answer).show()
lm.explain(prompt, continuation=answer, method="embedding_ig").show()
lm.attention(inputs, rollout=True, include_input=True)
lm.logit_lens(inputs, normalization=final_norm).show()
```

For causal models, the prompt and answer are tokenized separately. Include intentional spaces and apply your chat template first. Scores sum log probabilities of fixed answer tokens. Set `output_token` for one position. Deletion must leave a usable prompt. Sentences use a punctuation heuristic. Spans are half-open character offsets. Document lists are joined with newlines. Allocate context length yourself. Inspect the normalization used before projecting hidden states.

### Attention heads

Open [Qwen3-0.6B](preview/qwen-heads.html#layer=20&head=13). Select a query row to rank keys. Change the head or select Mean to compare it with the layer average. Download CSV saves the visible matrix. View in graph opens the matching attention block.

Use a backend that returns attention weights. The [Qwen example](examples/qwen.py) uses eager attention with a locally cached checkpoint and one short prompt.

```python
heads = lm.attention(inputs, include_input=True)
heads.export("heads.html")
heads.export("heads.npz")
heads.head(20, 13)  # Display a single head in a notebook.
```

The archive contains `attention[layer, head, query, key]` and zero-based `layers` and `heads` arrays. A single head keeps all four axes. Token labels appear in HTML when you pass a tokenizer and opt in. The archive omits labels.

Keep prompts short. Memory grows quadratically with sequence length. Interactive HTML supports up to 128 positions per axis and four million weights. Larger reports and notebook cells show head averages for up to 12 layers by default. Attention describes how the model mixes information. It does not measure a token's effect on the prediction.

### Point clouds, video and audio

Open the [point cloud](preview/points.html), [video](preview/video.html) or [audio](preview/audio.html). The [notebook](examples/modalities.ipynb) trains three small PyTorch classifiers on generated examples and displays the results without a server.

```python
cloud = MolaModel(point_net).explain_points(points, voxel_size=0.24, target=1, include_input=True)
motion = MolaModel(video_net).explain_video(clip, fps=12, target=1, include_input=True)
sound = MolaModel(audio_net).explain_audio(
    waveform, sample_rate=8000, window=800, target=1, include_input=True
)
sound.export("audio.html")
```

Pass one floating-point tensor. Points use `[1, N, features]` with XYZ first, video uses `[1, C, frames, H, W]` and audio uses `[1, C, samples]`. Each score drop is the original target score minus the score after replacing one voxel, frame or window. The default `baseline=0` moves affected points to the origin and zeros their features. Choose a baseline that makes sense for the model. The default limit is 256 groups, evaluated four at a time.

HTML includes input previews only with `include_input=True`. JSON omits them. Previews sample large clouds, accept up to 240 RGB or grayscale frames and mix up to a minute of audio to mono. Scoring uses the full tensor.

### Custom groups and targets

```python
from molamodel import detection, intervals, multimodal, segments, voxels

m.explain(image, target=segments(2, mask)).show()
m.explain(image, target=detection(4, box), method="occlusion").show()
m.explain(waveform, groups=intervals(waveform, 1600), target=1).show()
m.explain(video, groups=intervals(video, 4, axis=2), target=1).show()
m.explain(points, groups=voxels(points, 0.2), target=1).show()
multimodal(score, image, parts, grid=(3, 3), interactions=True).show()
```

Use the matching model for each line. Masks follow output resolution. Boxes use xyxy coordinates and class plus overlap matching. For spectrograms choose the frequency axis. Point clouds have shape `[1, N, features]` with XYZ first. Grouped occlusion repeats a group's score decrease at each member. For vision-language models provide a scalar `score(image, parts)` that keeps the answer fixed. Pair interactions measure the joint drop minus both separate drops.

## Inspection and advanced probes

```python
from molamodel import inspect_file, similarity, sparse_autoencoder, tracin

inspect_file("model.safetensors").show()
m.architecture().show()
m.weights(bins=16).show()
m.weights("head.weight", axis=0).show()
m.weights("head.weight", svd=True).show()
m.compare(other_model).show()
m.diagnose(batch, target=1).show()
features = m.activations(batch, "block")
m.nearest(example, batch, "block", k=5).show()
m.patch(example, "block", 1, source=clean).show()
m.heads(example, "projection", 1, width=768, num_heads=12).show()
m.tcav(batch, 1, "block", positives, controls).show()
m.concepts(example, "concept_layer", 1).show()
m.sanity(example, 1, method="saliency").show()
m.references(example, [0, mean_input], target=1).show()
cka = similarity(features, other_features)
encoder, report = sparse_autoencoder(features, width=64)
tracin([(checkpoint, learning_rate)], train, query, loss, layer="head").show()
m.influence(train, query, loss, layer="head").show()
```

Choose module names from `architecture()`. It shows declared modules. ONNX inspection reads graph nodes. SafeTensors inspection lists stored tensors and supports sharded indexes. Files alone cannot explain predictions.

Omit the source for zero ablation. Head ablation assumes contiguous equal-width heads entering the chosen projection. TCAV uses one control set per call. Repeat with independent controls. Concept units need known labels for semantic interpretation. Linear CKA compares representations of aligned examples. The sparse autoencoder is an experimental small-batch fit. Training influence methods require batched `(x, y)` tuples and a scalar loss. TracIn uses gradient alignment across checkpoints. The damped Hessian solver is intended for small models or selected layers.

## Performance and verification

Rust scans numeric blocks and compares pairs of tensors. Ordinary contiguous float32 CPU arrays pass by view. GPU weights transfer to CPU. Per-channel analysis, quantized conversion, histograms and singular values can allocate additional memory. Full singular value decomposition is opt-in and limited to two million matrix elements by default. The Python wrapper keeps forward passes and automatic differentiation in the existing framework.

`max_evaluations` limits perturbation groups or samples for supported methods. It excludes setup, original score, validation and some framework overhead. Start with a small sample. Attention matrices, gradient paths, repeated forward passes and influence calculations can dominate memory and run time. Use an isolated evaluation model when training or serving concurrently.

```sh
python -m pytest -q tests
python examples/benchmark.py
cargo fmt --check
cargo clippy --release -- -D warnings
```

The benchmark compares equivalent statistics on an in-memory 64 MiB float32 matrix over seven runs. It excludes file loading, transfers and inference.
