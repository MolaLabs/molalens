"""One Python entry point for model inspection and attribution."""

from . import influence, language, media, probes, tabular, vision
from .report import Report
from .weights import compare, weights


class MolaModel:
    """Inspect an existing model. Example: MolaModel(model).summary()."""

    def __init__(self, model, *, processor=None, tokenizer=None):
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.torch = hasattr(model, "named_modules") and hasattr(model, "parameters")
        self.framework = type(model).__module__.split(".")[0]
        if self.torch and self.framework == "__main__":
            self.framework = "torch"

    def summary(self):
        """Return the model inventory without inference. Example: print(m.summary())."""
        m = self.model
        facts = {"framework": self.framework}
        rows = []
        if self.torch:
            p = list(m.parameters())
            facts.update(
                parameters=sum(v.numel() for v in p),
                trainable=sum(v.numel() for v in p if v.requires_grad),
                weight_bytes=sum(v.numel() * v.element_size() for v in p),
            )
            for key, mod in [("model", m)] if not list(m.named_children()) else m.named_children():
                params = list(mod.parameters())
                rows.append(
                    {
                        "module": key,
                        "type": type(mod).__name__,
                        "parameters": sum(t.numel() for t in params),
                        "dtype": str(params[0].dtype).removeprefix("torch.") if params else None,
                    }
                )
        elif isinstance(m, dict):
            return Report(
                "Tensor inventory",
                [{"tensor": k, "shape": list(v.shape), "dtype": str(v.dtype)} for k, v in m.items()],
            )
        else:
            for k in (
                "n_features_in_",
                "n_classes_",
                "n_outputs_",
                "n_estimators",
                "max_depth",
                "learning_rate",
                "classes_",
            ):
                if hasattr(m, k):
                    rows.append({"property": k.rstrip("_"), "value": str(getattr(m, k))})
            if not rows:
                rows.append({"property": "interface", "value": "callable" if callable(m) else "unknown"})
        config = getattr(m, "config", None)
        for key in ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
            if hasattr(config, key):
                facts[key] = getattr(config, key)
        return Report(type(m).__name__, rows, facts)

    def graph(self, *inputs, backend="fx", **kwargs):
        """Trace a model. Example: m.graph(tokens, backend="export", use_cache=False)."""
        if not self.torch:
            raise TypeError("Use graph() on a PyTorch module or inspect_file() for ONNX")
        from .graph import exported, trace

        if backend == "export":
            return exported(self.model, inputs, kwargs)
        if backend != "fx" or kwargs:
            raise ValueError("Choose backend='fx' for positional inputs or 'export' for named inputs")
        return trace(self.model, inputs)

    def architecture(self):
        """Show the declared module hierarchy. Example: m.architecture()."""
        if not self.torch:
            return self.summary()
        rows = []
        for name, module in self.model.named_modules():
            params = list(module.named_parameters(recurse=False))
            rows.append(
                {
                    "module": name or "(root)",
                    "type": type(module).__name__,
                    "direct_parameters": sum(t.numel() for _, t in params),
                    "shapes": ", ".join("×".join(map(str, p.shape)) for _, p in params) or None,
                }
            )
        return Report(
            "Module tree", rows, {"scope": "declared modules", "model": type(self.model).__name__}
        )

    def capabilities(self):
        """List methods and prerequisites. Example: print(m.capabilities())."""
        result = []

        def add(group, needs):
            for method in group.split():
                result.append({"method": method, "needs": needs})

        if self.torch:
            add("weights diagnose", "numeric parameters or example")
            add("saliency integrated_gradients smoothgrad input_x_gradient", "differentiable scalar score")
            add("deeplift guided_backprop guided_gradcam", "compatible modules and activation functions")
            add("gradcam gradcam++ layercam scorecam eigencam", "spatial layer and image")
            add("occlusion ablation", "example and feature groups")
            add("patch heads concepts tcav nearest", "named layer and references")
            add("tracin influence", "training batch, query and loss")
            if self.tokenizer:
                add("embedding_ig token_ablation", "text and output score")
            if hasattr(self.model, "config"):
                add("attention logit_lens", "supported transformer outputs")
        elif isinstance(self.model, dict):
            add("weights compare", "numeric tensors")
        else:
            if hasattr(self.model, "coef_"):
                add("linear", "fitted linear predictor")
            if hasattr(self.model, "tree_"):
                add("decision_path", "a single fitted decision tree")
            if tabular.is_tree(self.model):
                add("treeshap interactions", "supported tree model")
            add("ablation lime kernelshap", "numeric score function and reference")
            add("feature_importance dependence counterfactual", "fitted estimator and records")
        return Report("Methods and requirements", result)

    def explain(self, x, *, target=None, method="auto", **options):
        """Attribute one output. Example: m.explain(image, target=3, method="gradcam")."""
        if self.torch:
            labels = getattr(getattr(self.model, "config", None), "label2id", {}) or {}
            if isinstance(target, str):
                if target not in labels:
                    raise ValueError("Choose a known label, class index or score function")
                target = labels[target]
            if self.tokenizer is not None and isinstance(x, (str, list, tuple)):
                if method == "token_ablation":
                    method = "ablation"
                return language.text_explain(
                    self.model, self.tokenizer, x, target=target, method=method, **options
                )
            if self.processor is not None:
                obj = self.processor(images=x, return_tensors="pt")
                param = next(self.model.parameters())
                x = obj["pixel_values"].to(device=param.device, dtype=param.dtype)
            return vision.explain(self.model, x, target=target, method=method, **options)
        if isinstance(self.model, dict) or not (callable(self.model) or hasattr(self.model, "predict")):
            raise TypeError(
                "Prediction explanations need a live model or score function. Use weights() for stored tensors."
            )
        return tabular.explain(self.model, x, target=target, method=method, **options)

    def explain_points(self, x, *, voxel_size, **options):
        """Occlude voxels of [1, N, features]. Example: m.explain_points(x, voxel_size=0.2)."""
        return media.points(self.model, x, voxel_size=voxel_size, **options)

    def explain_video(self, x, *, fps, **options):
        """Occlude frames of [1, C, T, H, W]. Example: m.explain_video(x, fps=24)."""
        return media.temporal(self.model, x, video=True, rate=fps, size=1, **options)

    def explain_audio(self, x, *, sample_rate, window=None, **options):
        """Occlude windows of [1, C, samples]. Example: m.explain_audio(x, sample_rate=16000)."""
        if not isinstance(sample_rate, int) or sample_rate < 1:
            raise ValueError("Use a positive integer sample rate")
        if window is None:
            window = max(1, sample_rate // 10)
        return media.temporal(self.model, x, video=False, rate=sample_rate, size=window, **options)

    def weights(self, *args, **kwargs):
        """Scan parameters. Example: m.weights('head.weight', bins=32)."""
        return weights(self.model, *args, **kwargs)

    def compare(self, other):
        """Compare tensors by name and shape. Example: m.compare(fine_tuned)."""
        return compare(self.model, other.model if isinstance(other, MolaModel) else other)

    def aggregate(self, x, *, target, method="auto", **options):
        """Average local tabular attributions. Example: m.aggregate(test[:20],target=1)."""
        import numpy as np

        if self.torch or target is None or method == "interactions" or len(np.shape(x)) != 2 or len(x) == 0:
            raise ValueError("Supply numeric rows and one fixed target for feature attribution")
        cols = tabular.names(self.model, x)
        total = np.zeros(len(cols))
        size = total.copy()
        for i in range(len(x)):
            row = x.iloc[i : i + 1] if hasattr(x, "iloc") else x[i : i + 1]
            r = self.explain(row, target=target, method=method, **options)
            total += r.values
            size += np.abs(r.values)
        rows = [
            {"feature": k, "mean_abs": s / len(x), "mean_signed": v / len(x)}
            for k, s, v in zip(cols, size, total)
        ]
        return Report(
            "Average contributions",
            sorted(rows, key=lambda a: -a["mean_abs"]),
            {"target": target, "method": r.details["method"], "units": r.details["units"], "rows": len(x)},
        )

    def decision_path(self, x):
        """Trace one fitted sklearn tree. Example: m.decision_path(row)."""
        return tabular.decision_path(self.model, x)

    def references(self, x, baselines, *, target, method=None, **options):
        """Measure sensitivity to the reference. Example: m.references(x,[0,mean],target=1)."""
        import numpy as np

        if method is None:
            method = (
                "integrated_gradients"
                if self.torch
                else ("linear" if hasattr(self.model, "coef_") else "ablation")
            )
        if (
            method
            not in (
                "integrated_gradients",
                "deeplift",
                "occlusion",
                "ablation",
                "linear",
                "kernelshap",
                "lime",
            )
            or "background" in options
        ):
            raise ValueError("Choose a method that uses baseline directly")
        rows = []
        values = []
        for i, base in enumerate(baselines):
            result = self.explain(x, target=target, method=method, baseline=base, **options)
            a = result.values
            values.append(a)
            rows.append(
                {
                    "reference": i,
                    "mean_abs": np.abs(a).mean(),
                    "mean_change_from_first": np.abs(a - values[0]).mean(),
                }
            )
        if len(values) < 2:
            raise ValueError("Pass at least two references")
        return Report("Reference sensitivity", rows, {"method": method}, np.stack(values))

    def feature_importance(self, x, y, **kwargs):
        """Measure held-out permutation importance. Example: m.feature_importance(test, labels)."""
        return tabular.importance(self.model, x, y, **kwargs)

    def dependence(self, x, feature, **kwargs):
        """Return the mean and individual response curves. Example: m.dependence(x, 0)."""
        return tabular.dependence(self.model, x, feature, **kwargs)

    def counterfactual(self, x, candidates, **kwargs):
        """Find observed alternatives. Example: m.counterfactual(row, candidates, target=1)."""
        return tabular.counterfactual(self.model, x, candidates, **kwargs)

    def activations(self, x, layer):
        """Read intermediate features. Example: m.activations(batch,'layer1')."""
        return probes.activations(self.model, x, layer)

    def diagnose(self, x, **kwargs):
        """Measure activity and gradients. Example: m.diagnose(batch, target=1)."""
        return probes.diagnose(self.model, x, **kwargs)

    def attention(self, inputs, *, include_input=False, **kwargs):
        """Return self-attention weights. Example: m.attention(tokens, rollout=True)."""
        if include_input and (self.tokenizer is None or "input_ids" not in inputs):
            raise ValueError("Token labels require a tokenizer and input_ids")
        report = language.attention(self.model, inputs, **kwargs)
        if include_input:
            report.preview = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].tolist())
        return report

    def logit_lens(self, inputs, **kwargs):
        """Project hidden states. Example: m.logit_lens(tokens, top_k=5)."""
        return language.logit_lens(self.model, inputs, self.tokenizer, **kwargs)

    def patch(self, x, layer, target, **kwargs):
        """Patch or ablate one module. Example: m.patch(x, 'block', 2, source=clean)."""
        return probes.patch(self.model, x, layer, target, **kwargs)

    def heads(self, x, projection, target, **kwargs):
        """Ablate attention heads. Example: m.heads(x, 'proj', score, width=64, num_heads=4)."""
        return probes.heads(self.model, x, projection, target, **kwargs)

    def tcav(self, x, target, layer, positive, negative):
        """Test concept sensitivity. Example: m.tcav(x,1,'block',striped,plain)."""
        return probes.tcav(self.model, x, target, layer, positive, negative)

    def concepts(self, x, layer, target, **kwargs):
        """Ablate concept units. Example: m.concepts(x,'concepts',0)."""
        return probes.concepts(self.model, x, layer, target, **kwargs)

    def nearest(self, x, reference, layer, **kwargs):
        """Rank similar examples. Example: m.nearest(x, train, 'block', k=3)."""
        return probes.nearest(self.model, x, reference, layer, **kwargs)

    def influence(self, train, query, loss, **kwargs):
        """Estimate local upweighting effects. Example: m.influence(train,query,loss,layer='head')."""
        return influence.influence(self.model, train, query, loss, **kwargs)

    def sanity(self, x, target, **kwargs):
        """Check attribution stability. Example: m.sanity(x, 1, method='saliency')."""
        return probes.sanity(self.model, x, target, **kwargs)
