"""Inspect the locally cached Qwen3 checkpoint without network access."""

from pathlib import Path

import numpy as np
from molamodel import MolaModel, html
from transformers import AutoModelForCausalLM, AutoTokenizer


def capture():
    checkpoint = "Qwen/Qwen3-0.6B"
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, dtype="auto", attn_implementation="eager"
    ).eval()
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    m = MolaModel(model, tokenizer=tokenizer)
    prompt = "The capital of France is Paris. The capital of Italy is"
    tokens = tokenizer(prompt, return_tensors="pt")["input_ids"]
    heads = m.attention({"input_ids": tokens}, include_input=True)
    heads.details.update(
        model="Qwen3-0.6B",
        layers=heads.values.shape[0],
        heads=heads.values.shape[1],
        tokens=tokens.shape[1],
    )
    graph = m.graph(tokens, backend="export")
    graph.details.update(
        model=checkpoint.split("/")[-1],
        layers=model.config.num_hidden_layers,
        heads=model.config.num_attention_heads,
    )
    return graph, m.architecture(), heads


if __name__ == "__main__":
    graph, modules, heads = capture()
    path = heads.export("qwen-heads.npz")
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["attention"], heads.values)
    heads.head(20, 13).export("qwen-L20-H13.npz")
    print(heads.values.shape, flush=True)
    print(f"{len(graph.rows):,} graph nodes · {graph.details['parameters']:,} parameters")
    Path("qwen.html").write_text(html(graph, modules, heads), encoding="utf-8")
    Path("qwen-heads.html").write_text(html(heads, graph, modules), encoding="utf-8")
