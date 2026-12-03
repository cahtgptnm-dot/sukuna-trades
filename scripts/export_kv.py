"""Export incremental (key/value cached) Kronos graphs for ``lite_engine.py``.

The plain ``s1.onnx`` graph re-reads the whole 512-candle window for every
generated candle, which is where a whole-watchlist scan spends almost all of
its time.  A causal transformer only ever needs the keys/values it has already
computed, so this script exports three extra graphs:

``s1_prefill.onnx``  full window -> last-token logits + all keys/values
``s1_step.onnx``     one new token + cached keys/values -> logits + new cache
``s2_step.onnx``     sampled s1 token + cached context keys/values -> logits

Math is unchanged: prefill uses the exact same scaled-dot-product attention as
the existing graph, and the step graphs are that same attention with a single
query row (so causal masking is a no-op).  Run once on a machine with PyTorch::

    python scripts/export_kv.py            # writes lite_kv/*.onnx (fp32)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for candidate in (ROOT / "Kronos", ROOT.parent / "kronos-mobile" / "Kronos"):
    if (candidate / "model" / "kronos.py").exists():
        sys.path.insert(0, str(candidate))
        break

from model import Kronos, KronosTokenizer  # noqa: E402

OUT = ROOT / "lite_kv"
OUT.mkdir(exist_ok=True)

MODEL_REPO = "NeoQuasar/Kronos-mini"
TOKENIZER_REPO = "NeoQuasar/Kronos-Tokenizer-2k"
TRACE_LEN = 48
TRACE_PAST = 48


def _rope_at(rotary, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotary embedding for absolute positions ``pos`` (shape [T]).

    Identical to ``RotaryPositionalEmbedding.forward`` when ``pos`` is
    ``arange(T)``; here it also accepts a single arbitrary position.
    """
    t = pos.to(rotary.inv_freq.dtype)
    freqs = torch.einsum("i,j->ij", t, rotary.inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


class PrefillS1(torch.nn.Module):
    """Full-window pass that also hands back the key/value cache."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pre, post, stamp):
        m = self.model
        x = m.embedding([pre, post])
        x = x + m.time_emb(stamp)
        keys, vals = [], []
        for layer in m.transformer:
            residual = x
            h = layer.norm1(x)
            attn = layer.self_attn
            b, seq, _ = h.shape
            n_heads, head_dim = attn.n_heads, attn.head_dim
            q = attn.q_proj(h).view(b, seq, n_heads, head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(b, seq, n_heads, head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(b, seq, n_heads, head_dim).transpose(1, 2)
            q, k = attn.rotary(q, k)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(b, seq, attn.d_model)
            x = residual + attn.out_proj(out)
            x = x + layer.ffn(layer.norm2(x))
            keys.append(k)
            vals.append(v)

        ctx = m.norm(x)
        logits = m.head(ctx[:, -1:, :])[:, 0]  # only the last row is sampled
        ctx_last = ctx[:, -1:, :]

        # s2's dependency layer rotates queries/keys at position 0, i.e. cos=1,
        # sin=0 — the rotary transform is the identity there.  The final row is
        # left out: the first step appends it, so cache indices line up.
        cross = m.dep_layer.cross_attn
        done = ctx[:, :-1, :]
        s2_k = cross.k_proj(done)
        s2_v = cross.v_proj(done)
        s2_k = s2_k.view(b, seq - 1, cross.n_heads, cross.head_dim).transpose(1, 2)
        s2_v = s2_v.view(b, seq - 1, cross.n_heads, cross.head_dim).transpose(1, 2)
        cache = [t for pair in zip(keys, vals) for t in pair]  # k0, v0, k1, v1, ...
        return (logits, ctx_last, *cache, s2_k, s2_v)


class StepS1(torch.nn.Module):
    """One new token against the cached keys/values."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pre, post, stamp, pos, *pasts):
        m = self.model
        n_layers = len(m.transformer)
        x = m.embedding([pre, post])
        x = x + m.time_emb(stamp)
        out_pasts = []
        for i, layer in enumerate(m.transformer):
            k_past, v_past = pasts[2 * i], pasts[2 * i + 1]
            residual = x
            h = layer.norm1(x)
            attn = layer.self_attn
            b, _, _ = h.shape
            n_heads, head_dim = attn.n_heads, attn.head_dim
            q = attn.q_proj(h).view(b, 1, n_heads, head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(b, 1, n_heads, head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(b, 1, n_heads, head_dim).transpose(1, 2)
            q = _rope_at(attn.rotary, q, pos)
            k = _rope_at(attn.rotary, k, pos)
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)
            # q_len == 1, so causal masking changes nothing
            att = torch.softmax((q @ k.transpose(-2, -1)) * head_dim ** -0.5, dim=-1)
            out = (att @ v).transpose(1, 2).contiguous().view(b, 1, attn.d_model)
            x = residual + attn.out_proj(out)
            x = x + layer.ffn(layer.norm2(x))
            out_pasts.extend([k, v])

        ctx = m.norm(x)
        logits = m.head(ctx)[:, 0]
        return (logits, ctx, *out_pasts)


class StepS2(torch.nn.Module):
    """Conditional s2 decoder fed one sampled s1 token at a time."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, s1_ids, ctx_row, k_past, v_past):
        m = self.model
        cross = m.dep_layer.cross_attn
        sibling = m.embedding.emb_s1(s1_ids)
        b, _, _ = sibling.shape
        n_heads, head_dim = cross.n_heads, cross.head_dim
        q = cross.q_proj(sibling).view(b, 1, n_heads, head_dim).transpose(1, 2)
        k = cross.k_proj(ctx_row).view(b, 1, n_heads, head_dim).transpose(1, 2)
        v = cross.v_proj(ctx_row).view(b, 1, n_heads, head_dim).transpose(1, 2)
        k = torch.cat([k_past, k], dim=2)
        v = torch.cat([v_past, v], dim=2)
        att = torch.softmax((q @ k.transpose(-2, -1)) * head_dim ** -0.5, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(b, 1, cross.d_model)
        x2 = m.dep_layer.norm(ctx_row + cross.out_proj(out))
        logits = m.head.cond_forward(x2)[:, 0]
        return (logits, k, v)


def export(module, args, path, input_names, output_names, dynamic):
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic,
        opset_version=17,
        dynamo=False,
    )
    print(f"wrote {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_REPO).eval()
    model = Kronos.from_pretrained(MODEL_REPO).eval()
    n_layers = len(model.transformer)
    head_dim = model.d_model // model.n_heads

    cache_names = [f"{kv}{i}" for i in range(n_layers) for kv in ("k", "v")]
    b, dim, past = 1, TRACE_LEN, TRACE_PAST
    zero_cache = [
        torch.zeros(b, model.n_heads, past, head_dim) for _ in range(2 * n_layers)
    ]

    dyn_cache = {
        name: {0: "B", 2: "PAST"} for name in cache_names
    }
    dyn_cache.update({f"s2{kv}": {0: "B", 2: "CTX"} for kv in ("k", "v")})

    export(
        PrefillS1(model),
        (torch.zeros(b, dim, dtype=torch.long), torch.zeros(b, dim, dtype=torch.long),
         torch.zeros(b, dim, 5)),
        OUT / "s1_prefill.onnx",
        ["pre", "post", "stamp"],
        ["logits", "ctxlast"] + cache_names + ["s2k", "s2v"],
        {
            "pre": {0: "B", 1: "L"},
            "post": {0: "B", 1: "L"},
            "stamp": {0: "B", 1: "L"},
            "logits": {0: "B"},
            "ctxlast": {0: "B"},
            **dyn_cache,
        },
    )

    export(
        StepS1(model),
        (
            torch.zeros(b, 1, dtype=torch.long),
            torch.zeros(b, 1, dtype=torch.long),
            torch.zeros(b, 1, 5),
            torch.zeros(1, dtype=torch.long),
            *zero_cache,
        ),
        OUT / "s1_step.onnx",
        ["pre", "post", "stamp", "pos"] + cache_names,
        ["logits", "ctx"] + [f"n{n}" for n in cache_names],
        {
            "pre": {0: "B"},
            "post": {0: "B"},
            "stamp": {0: "B"},
            "logits": {0: "B"},
            "ctx": {0: "B"},
            **{name: {0: "B", 2: "PAST"} for name in cache_names},
            **{f"n{name}": {0: "B", 2: "PAST"} for name in cache_names},
        },
    )

    export(
        StepS2(model),
        (
            torch.zeros(b, 1, dtype=torch.long),
            torch.zeros(b, 1, model.d_model),
            torch.zeros(b, model.n_heads, past, head_dim),
            torch.zeros(b, model.n_heads, past, head_dim),
        ),
        OUT / "s2_step.onnx",
        ["s1", "ctx", "k", "v"],
        ["logits", "nk", "nv"],
        {
            "s1": {0: "B"},
            "ctx": {0: "B"},
            "logits": {0: "B"},
            "k": {0: "B", 2: "CTX"},
            "v": {0: "B", 2: "CTX"},
            "nk": {0: "B", 2: "CTX"},
            "nv": {0: "B", 2: "CTX"},
        },
    )


if __name__ == "__main__":
    main()
