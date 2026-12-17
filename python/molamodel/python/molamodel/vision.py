"""PyTorch attribution. All input tensors include the batch axis."""

import math
from contextlib import contextmanager

import numpy as np

from .report import Report, completeness, spark


@contextmanager
def evaluation(model):
    import torch

    flags = [(m, m.training) for m in model.modules()]
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    try:
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            model.eval()
            yield
    finally:
        for m, flag in flags:
            m.training = flag


def layer_of(model, layer=None):
    import torch

    if isinstance(layer, str):
        return model.get_submodule(layer)
    if layer is not None:
        return layer
    candidates = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    if not candidates:
        raise ValueError("Choose a spatial layer or use occlusion")
    return candidates[-1]


def output_of(y):
    if hasattr(y, "logits"):
        return y.logits
    if isinstance(y, (list, tuple)):
        return y[0]
    return y


def scores(y, target):
    if callable(target):
        v = target(y)
    else:
        o = output_of(y)
        if o.ndim == 1:
            v = o
        elif o.ndim == 2:
            v = o[:, 0 if target is None else target]
        else:
            raise ValueError("Provide target=lambda out: ... returning one score per input")
    if v.ndim != 1:
        raise ValueError("Expected one score per input")
    return v


def resolve_target(y, target):
    if target is not None:
        return target
    o = output_of(y)
    if o.ndim == 2 and o.shape[1] > 1:
        return int(o[0].argmax())
    if o.ndim in (1, 2):
        return 0
    raise ValueError("Choose a scalar target for this output")


@contextmanager
def capture(layer):
    box = []

    def hook(m, args, out):
        box.append(output_of(out))

    h = layer.register_forward_hook(hook)
    try:
        yield box
    finally:
        h.remove()


def cam(model, x, target, method, layer, reshape, batch_size, limit):
    import torch
    from torch.nn import functional as F

    layer = layer_of(model, layer)
    with capture(layer) as saved:
        y = scores(model(x), target)
    if len(saved) != 1:
        raise ValueError("Choose a layer used exactly once")
    a = saved[0]
    gradient = method not in ("scorecam", "eigencam")
    if gradient:
        g = torch.autograd.grad(y.sum(), a)[0]
    if reshape is not None:
        a = reshape(a)
        if gradient:
            g = reshape(g)
    if a.ndim != 4 or x.ndim != 4:
        raise ValueError("CAM needs 2D feature maps. For patch tokens supply reshape=...")
    a = a.detach()
    if gradient:
        g = g.detach()
    if method == "gradcam":
        z = (a * g.mean((2, 3), keepdim=True)).sum(1)
    elif method == "gradcam++":
        g2 = g.square()
        den = 2 * g2 + a.sum((2, 3), keepdim=True) * g2 * g
        alpha = torch.where(den.abs() > 1e-10, g2 / den, torch.zeros_like(g))
        z = (a * (alpha * g.relu()).sum((2, 3), keepdim=True)).sum(1)
    elif method == "layercam":
        z = (a * g.relu()).sum(1)
    elif method == "eigencam":
        matrix = a[0].flatten(1).T.float()
        matrix = matrix - matrix.mean(0)
        u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
        z = (u[:, 0] * s[0]).view(1, *a.shape[-2:])
        if z.max() < -z.min():
            z = -z
    elif method == "scorecam":
        count = a.size(1)
        if count > limit:
            raise ValueError(
                f"Score-CAM needs {count} channel masks. Increase max_evaluations or use gradcam"
            )
        weights = []
        with torch.no_grad():
            for chunk in a[0].split(batch_size):
                mask = F.interpolate(chunk[:, None], x.shape[-2:], mode="bilinear", align_corners=False)
                mask -= mask.amin((2, 3), keepdim=True)
                mask = mask / mask.amax((2, 3), keepdim=True).clamp_min(1e-12)
                weights.append(scores(model(x * mask), target))
        z = (a * torch.cat(weights).softmax(0)[None, :, None, None]).sum(1)
    else:
        raise ValueError(method)
    return F.interpolate(z.relu()[:, None], x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]


def spatial_groups(x, window=None):
    import torch

    shape = x.shape[1:]
    dims = shape[-2:] if len(shape) >= 3 else shape
    if window is None:
        if len(shape) == 1:
            window = (1,)
        else:
            window = tuple(max(1, math.ceil(s / 7)) for s in dims)
    if isinstance(window, int):
        window = (window,) * len(dims)
    if len(window) > len(shape) or min(window) < 1:
        raise ValueError("Choose positive window sizes")
    dims = shape[-len(window) :]
    ids = torch.zeros(dims, dtype=torch.long, device=x.device)
    for axis, (size, w) in enumerate(zip(dims, window)):
        ix = torch.arange(size, device=x.device).view(*[size if j == axis else 1 for j in range(len(dims))])
        ids = ids * math.ceil(size / w) + ix // w
    return ids.expand(shape)


def perturb(model, x, target, base, groups, score, batch_size, limit):
    import torch

    labels = groups.unique()
    if labels.numel() > limit:
        raise ValueError(f"{len(labels)} groups exceed max_evaluations={limit}. Choose larger groups")
    out = torch.empty_like(x[0], dtype=torch.float32)
    with torch.no_grad():
        for chunk in labels.split(batch_size):
            masked = groups.unsqueeze(0) == chunk.reshape(-1, *([1] * groups.ndim))
            delta = score - scores(model(torch.where(masked, base, x)), target)
            for mask, d in zip(masked, delta):
                out[mask] = d
    return out


def top_region_check(model, x, base, attr, target, score):
    import torch

    # Compare deterministic input changes of equal area.
    with evaluation(model), torch.no_grad():
        a = attr.abs()
        if x.ndim >= 4 and a.ndim == x.ndim - 1:
            a = a.sum(0)
        flat = a.flatten()
        n = max(1, len(flat) // 10)
        gen = torch.Generator().manual_seed(7)
        picks = [flat.topk(n).indices, *[torch.randperm(len(flat), generator=gen)[:n] for _ in range(5)]]
        drops = []
        for ids in picks:
            mask = torch.zeros_like(flat, dtype=torch.bool)
            mask[ids.to(x.device)] = True
            y = model(torch.where(mask.reshape(a.shape), base, x))
            drops.append(score - float(scores(y, target)[0]))
    return Report(
        "Deletion check",
        [
            {
                "selected_drop": drops[0],
                "random_mean": float(np.mean(drops[1:])),
                "random_std": float(np.std(drops[1:])),
            }
        ],
        {"fraction": n / len(flat), "random_controls": 5, "units": "score decrease"},
    )


CAM = {"gradcam", "gradcam++", "layercam", "eigencam", "scorecam"}
GRAD = {
    "integrated_gradients",
    "smoothgrad",
    "saliency",
    "input_x_gradient",
    "deeplift",
    "guided_backprop",
    "guided_gradcam",
}


def explain(
    model,
    x,
    *,
    target=None,
    method="auto",
    baseline=0,
    layer=None,
    reshape=None,
    groups=None,
    window=None,
    batch_size=8,
    max_evaluations=256,
    steps=32,
    noise=0.1,
    seed=42,
    include_input=False,
):
    import torch

    if not torch.is_tensor(x) or len(x) != 1:
        raise ValueError("Pass one model-ready tensor with a leading batch dimension")
    if not x.is_floating_point():
        raise TypeError("Use floating inputs or the language adapter for text")
    if groups is not None or window is not None:
        if method == "auto":
            method = "occlusion"
        if method not in ("ablation", "occlusion"):
            raise ValueError("Groups and windows apply to occlusion or ablation")
    if min(batch_size, max_evaluations, steps) < 1:
        raise ValueError("Compute limits must be positive")
    x = x.detach().clone().requires_grad_(True)
    base = torch.as_tensor(baseline, dtype=x.dtype, device=x.device).expand_as(x)
    with evaluation(model):
        torch.random.default_generator.manual_seed(seed)
        with torch.no_grad():
            y = model(x)
            target = resolve_target(y, target)
            score = float(scores(y, target)[0])
        if method == "auto":
            method = (
                "gradcam"
                if x.ndim == 4
                and not getattr(getattr(model, "config", None), "patch_size", None)
                and any(isinstance(m, torch.nn.Conv2d) for m in model.modules())
                else ("occlusion" if x.ndim == 4 else "integrated_gradients")
            )
        meta = {"method": method, "target": getattr(target, "__name__", str(target)), "score": score}
        if method in ("integrated_gradients", "deeplift", "occlusion", "ablation"):
            meta["reference"] = float(baseline) if isinstance(baseline, (int, float)) else "provided"
        check = None
        if method in CAM:
            layer = layer_of(model, layer)
            meta["layer"] = next((k for k, m in model.named_modules() if m is layer), type(layer).__name__)
            if method == "eigencam":
                meta.pop("target")
                meta.pop("score")
                meta["scope"] = "class independent"
            a = cam(model, x, target, method, layer, reshape, batch_size, max_evaluations)
        elif method in ("occlusion", "ablation"):
            g = (
                spatial_groups(x, window)
                if groups is None
                else torch.as_tensor(groups, device=x.device).expand(x.shape[1:])
            )
            a = perturb(model, x, target, base, g, score, batch_size, max_evaluations)
            meta["groups"] = g.unique().numel()
            meta["units"] = "score decrease"

        elif method in GRAD:
            from captum import attr

            if steps > max_evaluations and method in ("integrated_gradients", "smoothgrad"):
                raise ValueError("Reduce steps or increase max_evaluations")

            def f(z):
                return scores(model(z), target)

            if method in ("guided_gradcam", "guided_backprop", "deeplift") and (
                callable(target) or not torch.is_tensor(y)
            ):
                raise ValueError("Choose a tensor-output model and class index for this Captum method")
            if method == "integrated_gradients":
                a = attr.IntegratedGradients(f).attribute(
                    x, baselines=base, n_steps=steps, internal_batch_size=batch_size
                )[0]
            elif method == "input_x_gradient":
                a = attr.InputXGradient(f).attribute(x)[0]
            elif method == "saliency":
                a = attr.Saliency(f).attribute(x, abs=False)[0]
            elif method == "smoothgrad":
                a = attr.NoiseTunnel(attr.Saliency(f)).attribute(
                    x,
                    nt_type="smoothgrad",
                    nt_samples=steps,
                    nt_samples_batch_size=min(batch_size, steps),
                    stdevs=float(noise),
                    abs=False,
                )[0]
            elif method == "guided_gradcam":
                a = attr.GuidedGradCam(model, layer_of(model, layer)).attribute(x, target=target)[0]
            elif method == "deeplift":
                a = attr.DeepLift(model).attribute(x, baselines=base, target=target)[0]
            else:
                a = attr.GuidedBackprop(model).attribute(x, target=target)[0]
        else:
            raise ValueError(f"Unknown torch method {method}. See capabilities().")
        a = a.detach()
        if not torch.isfinite(a).all():
            raise ValueError("Non-finite explanation. Check inputs and model outputs.")
        val = a.float().cpu().numpy()
        if method in ("integrated_gradients", "deeplift"):
            with torch.no_grad():
                ref = float(scores(model(base), target)[0])
            meta["reference_score"] = ref

            def check():
                return completeness(score, ref, val)
        elif method != "eigencam":

            def check():
                return top_region_check(model, x.detach(), base, a, target, score)

        rows = [
            {
                "shape": list(val.shape),
                "minimum": float(val.min()),
                "maximum": float(val.max()),
                "mean_abs": float(np.abs(val).mean()),
                "signal": spark(val),
            }
        ]
        if not val.any():
            meta["warning"] = "zero signal"
        result = Report("Attribution", rows, meta, val, check)
        if include_input:
            if x.ndim != 4:
                raise ValueError("Input previews require a batch of one image")
            result.preview = x.detach()[0].float().cpu().numpy().copy()
        return result
