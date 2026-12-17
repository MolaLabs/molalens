"""Explicit PyTorch probes for intermediate representations."""

import copy

import numpy as np

from .report import Report, effects
from .vision import capture, evaluation, layer_of, resolve_target, scores
from .weights import array


def forward(m, x):
    return m(**x) if isinstance(x, dict) else m(x)


def activations(m, x, layer):
    import torch

    with evaluation(m), torch.no_grad(), capture(layer_of(m, layer)) as acts:
        forward(m, x)
        if len(acts) != 1:
            raise ValueError("Select a layer called exactly once")
        return acts[0].detach().clone()


def diagnose(m, x, target=None, *, saturation=0.99):
    import torch

    hooks = []
    rows = []

    def register(name):
        def read(mod, args, y):
            if isinstance(y, torch.Tensor) and y.ndim:
                z = y.detach().float()
                row = {
                    "layer": name,
                    "mean": float(z.mean()),
                    "std": float(z.std(unbiased=False)),
                    "zero_pct": 100 * float((z == 0).float().mean()),
                    "invalid": int((~torch.isfinite(z)).sum()),
                }
                if isinstance(mod, (torch.nn.Tanh, torch.nn.Sigmoid)):
                    row["sat_pct"] = 100 * float(
                        (
                            (z.abs() >= saturation)
                            | ((z <= 1 - saturation) if isinstance(mod, torch.nn.Sigmoid) else False)
                        )
                        .float()
                        .mean()
                    )
                if z.ndim >= 2:
                    axis = 1 if z.ndim >= 4 else -1
                    channels = z.movedim(axis, 0).flatten(1)
                    row["silent"] = int((channels == 0).all(dim=1).sum())
                rows.append((row, y))

        return read

    with evaluation(m):
        try:
            for name, mod in m.named_modules():
                if not list(mod.children()):
                    hooks.append(mod.register_forward_hook(register(name or "output")))
            y = forward(m, x)
            t = resolve_target(y, target)
            active = [(r, v) for r, v in rows if v.requires_grad]
            if active:
                grads = torch.autograd.grad(scores(y, t).sum(), [v for r, v in active], allow_unused=True)
                for (r, _), g in zip(active, grads):
                    if g is not None:
                        r["grad_norm"] = float(g.norm())
            return Report(
                "Activation diagnostics",
                [r for r, _ in rows],
                {"scope": "this batch", "target": getattr(t, "__name__", str(t))},
            )
        finally:
            for hook in hooks:
                hook.remove()


def patch(m, x, layer, target, *, source=None, index=None, at_input=False):
    """Replace or zero a slice. Example: patch(m, x, "block", 1, source=clean)."""
    import torch

    module = layer_of(m, layer)
    sel = ... if index is None else index
    with evaluation(m), torch.no_grad():
        before = float(scores(forward(m, x), target).item())
        src = []
        if source is not None:

            def save(mod, args, out):
                src.append((args[0] if at_input else out[0] if isinstance(out, tuple) else out).clone())

            h = module.register_forward_hook(save)
            try:
                forward(m, source)
            finally:
                h.remove()
            if len(src) != 1:
                raise ValueError("Choose a module called once")
        seen = []

        def alter(v):
            seen.append(True)
            z = v.clone()
            z[sel] = src[0][sel] if src else 0
            return z

        def post(mod, args, out):
            return (alter(out[0]), *out[1:]) if isinstance(out, tuple) else alter(out)

        h = (
            module.register_forward_pre_hook(lambda mod, args: (alter(args[0]), *args[1:]))
            if at_input
            else module.register_forward_hook(post)
        )
        try:
            after = float(scores(forward(m, x), target).item())
        finally:
            h.remove()
        if len(seen) != 1:
            raise ValueError("Choose a module called once")
    return Report(
        "Activation patching" if src else "Layer ablation",
        [{"before": before, "after": after, "delta": after - before}],
        {"layer": str(layer), "site": "input" if at_input else "output"},
    )


def heads(m, x, projection, target, *, width, num_heads, source=None):
    """Ablate concatenated attention heads before their output projection."""
    if num_heads < 1 or width % num_heads:
        raise ValueError("Each head needs the same positive width")
    size = width // num_heads
    rows = []
    for i in range(num_heads):
        r = patch(
            m,
            x,
            projection,
            target,
            source=source,
            index=(..., slice(i * size, (i + 1) * size)),
            at_input=True,
        )
        rows.append(dict(head=i, **r.rows[0]))
    return Report(
        "Head patching" if source is not None else "Head ablation", rows, {"projection": str(projection)}
    )


def similarity(a, b):
    """Compute centered kernel alignment. Example: similarity(features_a, features_b)."""
    a, b = (np.asarray(array(t), dtype=np.float64).reshape(len(t), -1) for t in (a, b))
    if len(a) != len(b):
        raise ValueError("Provide the same examples in both batches")
    a, b = a - a.mean(0), b - b.mean(0)
    if max(a.shape[1], b.shape[1]) > len(a):
        u, v = a @ a.T, b @ b.T
        s = (u * v).sum()
    else:
        u, v = a.T @ a, b.T @ b
        s = np.linalg.norm(a.T @ b) ** 2
    den = np.linalg.norm(u) * np.linalg.norm(v)
    if not den:
        raise ValueError("CKA requires variation over examples")
    return float(s / den)


def nearest(m, x, reference, layer, *, k=5):
    import torch

    f = activations(m, x, layer).float().flatten(1)
    g = activations(m, reference, layer).float().flatten(1)
    if len(f) != 1:
        raise ValueError("Choose one query")
    v = torch.nn.functional.cosine_similarity(f, g, dim=1).cpu().numpy()
    return Report(
        "Nearest examples",
        [{"example": int(i), "cosine": v[i]} for i in np.argsort(-v)[:k]],
        {"layer": str(layer)},
        v,
    )


def tcav(m, x, target, layer, positive, negative):
    """Test concept directional sensitivity using one concept and control set."""
    import torch
    from sklearn.linear_model import LogisticRegression

    features = [array(activations(m, a, layer).float().flatten(1)) for a in (positive, negative)]
    labels = np.r_[np.ones(len(features[0])), np.zeros(len(features[1]))]
    clf = LogisticRegression(class_weight="balanced").fit(np.vstack(features), labels)
    direction = clf.coef_[0]
    if not np.linalg.norm(direction):
        raise ValueError("Concept and control cannot be separated")
    with evaluation(m), capture(layer_of(m, layer)) as acts:
        out = scores(forward(m, x), target)
        if len(acts) != 1:
            raise ValueError("Use a module called once")
        g = torch.autograd.grad(out.sum(), acts[0])[0].flatten(1)
        vals = array(g) @ (direction / np.linalg.norm(direction))
    return Report(
        "TCAV · one control set",
        [{"positive_share": np.mean(vals > 0), "mean_derivative": vals.mean(), "examples": len(vals)}],
        {"layer": str(layer), "scope": "directional sensitivity"},
        vals,
    )


def concepts(m, x, layer, target, *, names=None, reference=0):
    """Intervene on a declared concept bottleneck, one concept at a time."""
    import torch

    c = activations(m, x, layer)
    if c.ndim != 2 or len(c) != 1:
        raise ValueError("Expected one vector of concept scores")
    module = layer_of(m, layer)
    with evaluation(m), torch.no_grad():
        baseline = scores(forward(m, x), target)[0].item()
        deltas = []
        for j in range(c.shape[1]):
            changed = c.clone()
            changed[:, j] = reference
            h = module.register_forward_hook(lambda *_, changed=changed: changed)
            try:
                deltas.append(baseline - scores(forward(m, x), target)[0].item())
            finally:
                h.remove()
    return effects(
        "Concept interventions",
        names or range(len(deltas)),
        deltas,
        {"score": baseline, "reference": reference},
        key="concept",
    )


def sparse_autoencoder(features, *, width=32, steps=100, l1=0.01, seed=0):
    """Fit a small exploratory sparse autoencoder to supplied activations."""
    import torch
    from torch import nn

    x = torch.as_tensor(features, dtype=torch.float32, device="cpu").detach().flatten(1)
    if steps < 1 or width < 1:
        raise ValueError("Use positive width and steps")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        auto = nn.Sequential(nn.Linear(x.size(1), width), nn.ReLU(), nn.Linear(width, x.size(1)))
        opt = torch.optim.Adam(auto.parameters(), lr=0.01)
        for _ in range(steps):
            z = auto[:2](x)
            mse = (auto[2](z) - x).square().mean()
            loss = mse + l1 * z.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = auto[:2](x)
            mse = (auto[2](z) - x).square().mean()
    return auto, Report(
        "Sparse features",
        [
            {
                "feature": i,
                "active_pct": float((v > 0).float().mean()) * 100,
                "mean": float(v.mean()),
                "peak": float(v.max()),
            }
            for i, v in enumerate(z.T)
        ],
        {"mse": mse.item(), "steps": steps},
        z.numpy(),
    )


def sanity(m, x, target, *, method="saliency", trials=3, noise=0.01, seed=42, **kwargs):
    """Compare attribution maps under input noise and weight randomization."""
    import torch

    from .vision import explain

    if not isinstance(target, int):
        raise TypeError("Select a fixed class index")

    def attr(model, z):
        return explain(model, z, target=target, method=method, **kwargs).values.ravel()

    original = attr(m, x)

    def corr(test):
        if not original.std() or not test.std():
            return None
        return float(np.corrcoef(original, test)[0, 1])

    rows = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for i in range(trials):
            noisy = x + noise * torch.randn(x.shape, dtype=x.dtype).to(x.device)
            rows.append({"test": "input noise", "trial": i, "correlation": corr(attr(m, noisy))})
        alt = copy.deepcopy(m)
        changed = 0
        for mod in alt.modules():
            if not list(mod.children()) and hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
                changed += 1
        if changed:
            rows.append({"test": "randomized layers", "trial": 0, "correlation": corr(attr(alt, x))})
    return Report("Attribution sanity checks", rows, {"method": method, "randomized_layers": changed})
