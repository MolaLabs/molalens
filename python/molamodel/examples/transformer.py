"""Token effects in a tiny GPT-2 trained locally on a synthetic copy task."""

from pathlib import Path

import torch
from molamodel import MolaModel, html
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def examples():
    torch.manual_seed(11)
    torch.set_num_threads(1)
    words = [
        "[UNK]",
        "[MASK]",
        "red",
        "blue",
        "green",
        "gold",
        "the",
        "key",
        "is",
        "in",
        "box",
        "beside",
        "open",
    ]
    tok = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", mask_token="[MASK]")
    config = GPT2Config(
        n_layer=2,
        n_head=2,
        n_embd=32,
        n_positions=24,
        vocab_size=len(words),
        attn_implementation="eager",
        use_cache=False,
        bos_token_id=None,
        eos_token_id=None,
    )
    model = GPT2LMHeadModel(config)
    colors = words[2:6]
    prompts = [f"the key is in the {x} box beside the {y} box open the" for x in colors for y in colors]
    ids = tokenizer(prompts, return_tensors="pt")["input_ids"]
    labels = ids[:, 5]
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(45):
        opt.zero_grad()
        score = model(input_ids=ids).logits[:, -1]
        loss = torch.nn.functional.cross_entropy(score, labels)
        loss.backward()
        opt.step()
    m = MolaModel(model.eval(), tokenizer=tokenizer)
    prompt = prompts[6]
    inputs = {"input_ids": ids[6:7]}
    result = m.explain(prompt, continuation=" blue")
    result.details.update(
        {"model": "GPT-2 · Synthetic copy task", "target": "blue", "replacement": "[MASK]"}
    )
    return [
        result,
        m.attention(inputs, include_input=True),
        m.attention(inputs, rollout=True, include_input=True),
        m.architecture(),
        m.weights(bins=24),
    ]


if __name__ == "__main__":
    reports = examples()
    print(reports[0])
    Path("transformer.html").write_text(html(*reports), encoding="utf-8")
