"""Find which cached graph deviates: prefill vs old s1, and step-s2 vs old s2."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lite_engine import _bits, _time_stamps, LitePredictor  # noqa: E402

p = LitePredictor(max_context=2048, threads=1)
rng = np.random.default_rng(0)
B, L = 1, 64
pre = rng.integers(0, 1024, (B, L)).astype(np.int64)
post = rng.integers(0, 1024, (B, L)).astype(np.int64)
stamp = rng.random((B, L, 5)).astype(np.float32)
stamp[..., 0] = rng.integers(0, 60, (B, L))
stamp[..., 1] = rng.integers(0, 24, (B, L))
stamp[..., 2] = rng.integers(0, 7, (B, L))
stamp[..., 3] = rng.integers(0, 32, (B, L))
stamp[..., 4] = rng.integers(0, 13, (B, L))

logits_old, ctx_old = p._decode_s1(pre, post, stamp)
print("old s1 logits", logits_old.shape, "ctx", ctx_old.shape)

raw = p._get("s1_prefill.onnx", p.KV_DIR if hasattr(p, "KV_DIR") else None) if False else None
from lite_engine import KV_DIR  # noqa: E402

pref = p._get("s1_prefill.onnx", KV_DIR)
raw = pref.run(None, {"pre": pre, "post": post, "stamp": stamp})
names = [o.name for o in pref.get_outputs()]
out = dict(zip(names, raw))
lp = out["logits"]
lo = logits_old[:, -1]
print("prefill logits", lp.shape)
print("logit max|diff|", np.abs(lp - lo).max(), "mean", np.abs(lp - lo).mean())
print("prefill ctxlast vs ctx[:,-1]", np.abs(out["ctxlast"][:, 0] - ctx_old[:, -1]).max())

# s2: old graph called with full ctx, new step graph with last row
s1tok = np.array([[321]], dtype=np.int64)
old_s2 = p._decode_s2(ctx_old, s1tok)[:, -1]
step2 = p._get("s2_step.onnx", KV_DIR)
# migrate caches from prefill (ctx rows 0..L-2) then append the last row
res = step2.run(["logits", "nk", "nv"], {"s1": s1tok, "ctx": out["ctxlast"], "k": out["s2k"], "v": out["s2v"]})
print("s2 logit max|diff|", np.abs(res[0] - old_s2).max())

# step1: feed the real last token as the "new" token, compare with a full pass
tok = rng.integers(0, 1024, (B, 1)).astype(np.int64)
tok2 = rng.integers(0, 1024, (B, 1)).astype(np.int64)
st = stamp[:, :1].copy()
full_pre = np.concatenate([pre, tok], axis=1)
full_post = np.concatenate([post, tok2], axis=1)
full_stamp = np.concatenate([stamp, st], axis=1)
lg, cx = p._decode_s1(full_pre, full_post, full_stamp)
feeds = {"pre": tok, "post": tok2, "stamp": st, "pos": np.array([L], dtype=np.int64)}
for i in range(4):
    feeds[f"k{i}"] = out[f"k{i}"]
    feeds[f"v{i}"] = out[f"v{i}"]
s1_step = p._get("s1_step.onnx", KV_DIR)
r = s1_step.run(None, feeds)
print("step1 logit max|diff|", np.abs(r[0] - lg[:, -1]).max())
print("step1 ctx max|diff|", np.abs(r[1][:, 0] - cx[:, -1]).max())
