"""Token, passage, attention and hidden-state measurements."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from .report import Report, completeness, effects, spark
from .vision import evaluation, output_of, resolve_target, scores


def text_explain(
    model,
    tokenizer,
    text,
    *,
    target=None,
    continuation=None,
    method="auto",
    group_by="token",
    spans=None,
    replacement=None,
    steps=24,
    max_evaluations=128,
    output_token=None,
):
    import torch

    if isinstance(text, str) and group_by == "document":
        raise ValueError("Pass a list of document strings")
    doc = not isinstance(text, str)
    if spans is not None:
        if doc or group_by not in ("token", "phrase"):
            raise ValueError("Pass character spans for a single string")
        group_by = "phrase"
    if group_by == "phrase" and not spans:
        raise ValueError("Supply spans=[(start, end), ...] in characters")
    if group_by == "sentence":
        if doc:
            raise ValueError("Use a single string for sentence grouping")
        spans = [
            (m.start(), m.end())
            for m in re.finditer(r".+?(?:[.!?]+(?=\s|$)|$)", text, re.DOTALL)
            if m.group().strip()
        ]
    if spans and any(not 0 <= i < j <= len(text) for i, j in spans):
        raise ValueError("Each span must be inside the text")
    if doc:
        parts = list(text)
        if not parts or not all(isinstance(s, str) for s in parts):
            raise ValueError("Provide nonempty document strings")
        source = "\n".join(parts)
    else:
        source = text
    device = next(model.parameters()).device

    def encode(s, special):
        return tokenizer(s, return_tensors="pt", add_special_tokens=special)["input_ids"].to(device)

    ids = encode(source, continuation is None)
    if ids.shape[1] == 0:
        raise ValueError("Prompt must have at least one token")
    answer = encode(continuation, False) if continuation is not None else None
    if answer is not None and not answer.numel():
        raise ValueError("Choose a nonempty continuation")
    special = set(getattr(tokenizer, "all_special_ids", []))
    labels = tokenizer.convert_ids_to_tokens(ids[0].tolist())
    meta = {
        "method": "ablation" if method == "auto" else method,
        "group": "document" if doc else group_by,
        "tokenizer": type(tokenizer).__name__,
        "prompt_tokens": ids.shape[1],
    }
    with evaluation(model):
        if answer is None:
            with torch.no_grad():
                target = resolve_target(model(input_ids=ids), target)
            meta.update(target=getattr(target, "__name__", str(target)), units="model score")
        else:
            if target is not None:
                raise ValueError("Use output_token to select a continuation position")
            meta.update(
                units="log probability",
                target="continuation" if output_token is None else f"token {output_token}",
                tokens=answer.numel(),
            )

        def score(t, embedded=False):
            if answer is None:
                obj = model(inputs_embeds=t) if embedded else model(input_ids=t)
                return scores(obj, target)
            suffix = answer[:, :-1].expand(len(t), -1)
            if embedded:
                inputs = torch.cat((t, model.get_input_embeddings()(suffix).detach()), dim=1)
                out = model(inputs_embeds=inputs)
            else:
                out = model(input_ids=torch.cat((t, suffix), 1))
            logits = output_of(out)[:, -answer.shape[1] :].float()
            v = logits.log_softmax(-1).gather(-1, answer.expand(len(t), -1).unsqueeze(-1)).squeeze(-1)
            return v.sum(-1) if output_token is None else v[:, output_token]

        with torch.no_grad():
            orig = float(score(ids)[0])
        meta["score"] = orig
        if method in ("integrated_gradients", "embedding_ig"):
            if steps < 1 or steps > max_evaluations:
                raise ValueError("Set steps within max_evaluations")
            if group_by != "token" or doc:
                raise ValueError("Use token groups with embedding gradients")
            from captum.attr import IntegratedGradients

            emb = model.get_input_embeddings()
            x = emb(ids).detach()
            base = (
                torch.zeros_like(x)
                if replacement is None
                else emb(torch.full_like(ids, replacement)).detach()
            )
            for i, v in enumerate(ids[0].tolist()):
                if v in special:
                    base[:, i] = x[:, i]
            ref = float(score(base, True).detach()[0])
            attr = IntegratedGradients(lambda z: score(z, True)).attribute(
                x, base, n_steps=steps, internal_batch_size=1
            )
            vals = attr.sum(-1)[0].detach().cpu().numpy()
            return effects(
                "Embedding attribution",
                labels,
                vals,
                meta | {"reference": ref},
                key="token",
                check=lambda: completeness(orig, ref, vals),
            )
        if method not in ("auto", "ablation", "occlusion"):
            raise ValueError("Choose ablation or embedding_ig for text")
        with torch.no_grad():
            if spans:
                names = [f"{i}–{j} · {source[i:j].strip()}" for i, j in spans]
                indices = range(len(spans))
                meta["replacement"] = "delete and retokenize"

                def change(i):
                    start, end = spans[i]
                    return encode(source[:start] + source[end:], answer is None)
            elif doc:
                names = [f"Document {i + 1}" for i in range(len(parts))]

                def change(i):
                    return encode("\n".join(parts[:i] + parts[i + 1 :]), answer is None)

                indices = range(len(parts))
                meta["replacement"] = "remove document"
            else:
                if group_by != "token":
                    raise ValueError("Pass documents as a list, or group_by='token'")
                indices = [i for i, v in enumerate(ids[0].tolist()) if v not in special]
                names = [f"{i} · {labels[i]}" for i in indices]
                mask = replacement if replacement is not None else getattr(tokenizer, "mask_token_id", None)
                meta["replacement"] = f"id {mask}" if mask is not None else "delete token"

                def change(i):
                    if mask is None:
                        return torch.cat((ids[:, :i], ids[:, i + 1 :]), 1)
                    changed = ids.clone()
                    changed[:, i] = mask
                    return changed

            if len(indices) > max_evaluations:
                raise ValueError(
                    f"{len(indices)} perturbations exceed max_evaluations. Group the prompt into passages."
                )
            vals = []
            for i in indices:
                edited = change(i)
                if not edited.numel():
                    raise ValueError("Provide a replacement token or leave at least one prompt token")
                vals.append(orig - float(score(edited)[0]))
            return effects("Context ablation", names, vals, meta, key="input")


class AttentionReport(Report):
    """Attention for the first batch item, indexed by layer, head, query and key."""

    def head(self, layer, head):
        """Keep one matrix and its source indices. Example: attention.head(17, 3)."""
        if not (0 <= layer < len(self.values) and 0 <= head < self.values.shape[1]):
            raise IndexError("Layer or head outside this report")
        matrix = self.values[layer, head]
        details = {k: v for k, v in self.details.items() if k not in ("layers", "heads")} | {
            "layer": self.details.get("layer", layer),
            "head": self.details.get("head", head),
        }
        row = {
            "layer": details["layer"],
            "head": details["head"],
            "peak": float(matrix.max()),
            "last_token": spark(matrix[-1]),
        }
        return replace(self, rows=[row], details=details, values=matrix[None, None])

    def export(self, path):
        """Save full precision weights without token text. Example: attention.export("heads.npz")."""
        path = Path(path)
        if path.suffix != ".npz":
            return super().export(path)
        layers, heads = self.values.shape[:2]
        np.savez_compressed(
            path,
            attention=self.values,
            layers=np.arange(layers) + self.details.get("layer", 0),
            heads=np.arange(heads) + self.details.get("head", 0),
        )
        return path


def attention(model, inputs, *, rollout=False):
    import torch

    with evaluation(model), torch.no_grad():
        att = model(**inputs, output_attentions=True).attentions
        if not att or att[0] is None:
            raise ValueError(
                "Load a model that supports returning attention weights, e.g. eager attention."
            )
        weights = torch.stack([a[0].float() for a in att])
        if rollout:
            if weights.shape[-2] != weights.shape[-1]:
                raise ValueError("Rollout needs square self-attention")
            identity = torch.eye(weights.shape[-1], device=weights.device)
            joint = identity
            layers = []
            for a in weights.mean(1):
                a = a + identity
                joint = (a / a.sum(-1, keepdim=True)) @ joint
                layers.append(joint)
            weights = torch.stack(layers)
        a = weights.cpu().numpy()
        rows = [
            {
                "layer": i,
                "peak": float(w.max()),
                "last_token": spark(w[..., -1, :].mean(0) if w.ndim == 3 else w[-1]),
            }
            for i, w in enumerate(a)
        ]
        report_type = Report if rollout else AttentionReport
        return report_type(
            "Attention rollout" if rollout else "Self-attention",
            rows,
            {"example": 0, "interpretation": "diagnostic only"},
            a,
        )


def logit_lens(model, inputs, tokenizer=None, *, normalization=None, position=-1, top_k=3):
    import torch

    with evaluation(model), torch.no_grad():
        states = model(**inputs, output_hidden_states=True).hidden_states
        head = model.get_output_embeddings()
        if head is None:
            raise ValueError("Provide a causal language model with an output head")
        rows = []
        for i, state in enumerate(states):
            h = state[0, position]
            if normalization is not None and i < len(states) - 1:
                h = normalization(h)
            scores = head(h).float().softmax(-1)
            vals, ids = scores.topk(min(top_k, len(scores)))
            tokens = (
                tokenizer.convert_ids_to_tokens(ids.tolist())
                if tokenizer is not None
                else list(map(str, ids.tolist()))
            )
            rows.append(
                {
                    "layer": i,
                    "top": tokens[0],
                    "probability": float(vals[0]),
                    "alternatives": " · ".join(tokens[1:]),
                }
            )
        return Report("Logit lens", rows, {"position": position, "example": 0})


def multimodal(score, image, parts, *, grid=(4, 4), baseline=0, interactions=False, max_evaluations=128):
    """Measure a fixed answer score. Example: multimodal(score, image, passages)."""
    if isinstance(parts, str):
        raise TypeError("Pass a list of prompt spans")
    h, w = image.shape[-2:]
    ny, nx = grid
    if not (1 <= ny <= h and 1 <= nx <= w):
        raise ValueError("Choose a grid within the image dimensions")
    n = ny * nx + len(parts) + (ny * nx * len(parts) if interactions else 0)
    if n > max_evaluations:
        raise ValueError("Reduce grid or groups")
    full = float(score(image, parts))
    texts = [parts[:i] + parts[i + 1 :] for i in range(len(parts))]
    text_delta = [full - float(score(image, t)) for t in texts]
    image_delta = np.zeros(grid)
    joint = np.zeros((*grid, len(parts))) if interactions else None
    for i, j in np.ndindex(grid):
        x = image.clone() if hasattr(image, "clone") else image.copy()
        x[..., i * h // ny : (i + 1) * h // ny, j * w // nx : (j + 1) * w // nx] = baseline
        delta = full - float(score(x, parts))
        image_delta[i, j] = delta
        if interactions:
            for k, t in enumerate(texts):
                joint[i, j, k] = full - float(score(x, t)) - delta - text_delta[k]
    rows = [{"input": f"span {i}", "effect": d} for i, d in enumerate(text_delta)]
    rows.extend({"input": f"patch {i},{j}", "effect": image_delta[i, j]} for i, j in np.ndindex(grid))
    return Report(
        "Image and text ablation",
        sorted(rows, key=lambda x: -abs(x["effect"])),
        {"score": full, "evaluations": n + 1},
        {"image": image_delta, "text": text_delta, "interaction": joint},
    )
