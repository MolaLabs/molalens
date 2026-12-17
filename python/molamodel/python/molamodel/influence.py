"""Training example analyses for small differentiable models or selected layers."""

import numpy as np

from .report import Report
from .vision import evaluation, output_of


def _parameters(model, layer):
    mod = model if layer is None else model.get_submodule(layer)
    params = [p for p in mod.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Select a layer with trainable parameters")
    return params


def _grad(m, params, xy, loss, graph=False):
    import torch

    x, y = xy
    v = loss(output_of(m(x)), y).mean()
    return torch.cat([p.reshape(-1) for p in torch.autograd.grad(v, params, create_graph=graph)])


def _rows(title, values, meta):
    return Report(
        title,
        [{"example": int(i), "influence": float(values[i])} for i in np.argsort(-values)],
        meta,
        values,
    )


def tracin(checkpoints, train, query, loss, *, layer=None):
    """Accumulate gradient alignment. Pass (model, learning rate) pairs and batched (x, y) tuples."""
    import torch

    x, y = train
    values = np.zeros(len(y))
    count = 0
    for model, lr in checkpoints:
        with evaluation(model):
            params = _parameters(model, layer)
            q = _grad(model, params, query, loss)
            for i in range(len(y)):
                g = _grad(model, params, (x[i : i + 1], y[i : i + 1]), loss)
                values[i] += float(lr) * float(torch.dot(g, q))
            count += 1
    if not count:
        raise ValueError("Supply at least one checkpoint")
    return _rows(
        "TracIn", values, {"checkpoints": count, "layer": layer or "all", "positive": "gradient alignment"}
    )


def influence(model, train, query, loss, *, layer=None, damping=0.1, iterations=50, tol=1e-5):
    """Estimate test loss change under upweighting via damped Hessian products."""
    import torch

    if damping <= 0 or iterations < 1:
        raise ValueError("Use positive damping and iterations")
    x, y = train
    params = _parameters(model, layer)
    with evaluation(model):
        q = _grad(model, params, query, loss)
        g = _grad(model, params, train, loss, True)
        solution = torch.zeros_like(q)
        residual = q.clone()
        direction = residual.clone()
        rr = residual @ residual
        steps = 0
        for _ in range(iterations):
            if float(rr.sqrt()) <= tol:
                break
            h = torch.autograd.grad(g, params, grad_outputs=direction, retain_graph=True)
            hv = torch.cat([v.flatten() for v in h]) + damping * direction
            denom = direction @ hv
            if denom <= 0:
                raise ValueError(
                    "Non-positive curvature. Increase damping or restrict analysis to the head."
                )
            solution += (rr / denom) * direction
            residual -= (rr / denom) * hv
            new = residual @ residual
            direction = residual + (new / rr) * direction
            rr = new
            steps += 1
        values = np.array(
            [
                -float(solution @ _grad(model, params, (x[i : i + 1], y[i : i + 1]), loss))
                for i in range(len(y))
            ]
        )
    return _rows(
        "Influence · upweighting",
        values,
        {
            "damping": damping,
            "steps": steps,
            "residual": float(rr.sqrt()),
            "converged": bool(rr.sqrt() <= tol),
            "positive": "increased query loss",
        },
    )
