import numpy as np
import torch
from molamodel import MolaModel
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

vocab = {"[UNK]": 0, "the": 1, "red": 2, "fox": 3, "runs": 4}
tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")
config = GPT2Config(
    n_layer=2,
    n_head=2,
    n_embd=12,
    n_positions=24,
    vocab_size=5,
    attn_implementation="eager",
    use_cache=False,
    bos_token_id=None,
    eos_token_id=None,
)
torch.manual_seed(7)
m = GPT2LMHeadModel(config).eval()
inputs = {"input_ids": torch.tensor([[1, 2, 3]])}


def test_lm():
    w = MolaModel(m, tokenizer=tokenizer)
    r = w.explain("the red fox", continuation="runs")
    assert r.values.shape == (3,)
    docs = w.explain(["the red", "fox"], continuation="runs", group_by="document")
    assert len(docs.values) == 2
    ig = w.explain("the red fox", continuation="runs", method="embedding_ig", steps=40)
    assert abs(ig.validate().rows[0]["residual"]) < 0.01
    np.testing.assert_allclose(w.attention(inputs, rollout=True).values.sum(-1), 1, atol=1e-5)
    assert w.attention(inputs, include_input=True).preview == ["the", "red", "fox"]
    assert w.attention(inputs).preview is None
    assert w.attention(inputs).values.shape == (2, 2, 3, 3)
    assert len(w.logit_lens(inputs).rows) == 3

    def target(y):
        return y.logits[:, -1, 4]

    assert len(w.heads(inputs, "transformer.h.0.attn.c_proj", target, num_heads=2, width=12).rows) == 2


def test_spans():
    w = MolaModel(m, tokenizer=tokenizer)
    a = w.explain("the red. fox runs.", continuation="runs", group_by="sentence")
    b = w.explain("the red. fox runs.", continuation="runs", spans=[(0, 8), (8, 18)])
    assert len(a.rows) == 2
    np.testing.assert_allclose(a.values, b.values)
