"""Parity + speed check: cached (key/value) decoder vs the original s1 graph.

Greedy decoding makes the comparison deterministic, so any difference is pure
floating-point rounding from the incremental path rather than sampling noise.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

PRED_LEN, N = 24, 512


def make_frame(seed):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(rng.normal(0, 0.002, N).cumsum())
    open_ = close * (1 + rng.normal(0, 0.0005, N))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.001, N)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.001, N)))
    vol = rng.integers(1_000_000, 5_000_000, N).astype(float)
    stamps = pd.date_range(end=pd.Timestamp("2026-12-01 20:00"), periods=N, freq="h")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": vol, "amount": close * vol})
    return df, stamps


def load(kv_dir=None):
    if kv_dir:
        os.environ["LITE_KV_DIR"] = kv_dir
    else:
        os.environ["LITE_KV_DIR"] = str(ROOT / "lite_kv_missing")
    sys.modules.pop("lite_engine", None)
    import lite_engine
    return lite_engine.LitePredictor(max_context=2048, threads=1)


def run(pred, df, stamps, use_kv, samples=1):
    x_ts = pd.Series(stamps)
    y_ts = pd.Series(pd.date_range(start=stamps[-1] + pd.Timedelta(hours=1),
                                  periods=PRED_LEN, freq="h"))
    top_k, top_p = (1, 1.0) if samples == 1 else (0, 0.9)
    t0 = time.perf_counter()
    z = pred.predict(df=df, x_timestamp=x_ts, y_timestamp=y_ts, pred_len=PRED_LEN,
                     T=1.0, top_k=top_k, top_p=top_p, sample_count=samples,
                     return_paths=True, use_kv=use_kv)
    return time.perf_counter() - t0, z


base = load()
df, stamps = make_frame(7)
last_close = float(df["close"].iloc[-1])

_, z_base = run(base, df, stamps, use_kv=False)          # warm
t_base, z_base = run(base, df, stamps, use_kv=False)

kv = load(str(ROOT / "lite_kv"))
print(f"kv graphs present: {kv.kv_ready}")
_, z_kv = run(kv, df, stamps, use_kv=True)
t_kv, z_kv = run(kv, df, stamps, use_kv=True)

a, b = z_base[0, :, 3], z_kv[0, :, 3]
rel = np.abs(a - b) / last_close * 100
print(f"\ngreedy decode, {N}-candle window, {PRED_LEN}-candle horizon, 1 sample")
print(f"  original s1 graph : {t_base:6.2f}s")
print(f"  cached kv decoder : {t_kv:6.2f}s   ({t_base / t_kv:.1f}x faster)")
print(f"  path diff: mean {rel.mean():.5f}%  max {rel.max():.5f}%  "
      f"endpoint {abs(a[-1] - b[-1]) / last_close * 100:.5f}%")
print(f"  direction match: {np.sign(a[-1] - last_close) == np.sign(b[-1] - last_close)}")

# 5 samples, the way the app actually scans
t5_base, z5_base = run(base, df, stamps, use_kv=False, samples=5)
t5_kv, z5_kv = run(kv, df, stamps, use_kv=True, samples=5)
mean_a, mean_b = z5_base.mean(axis=0)[:, 3], z5_kv.mean(axis=0)[:, 3]
rel5 = np.abs(mean_a - mean_b) / last_close * 100
print(f"\n5 samples: original {t5_base:6.2f}s -> cached {t5_kv:6.2f}s "
      f"({t5_base / t5_kv:.1f}x)")
print(f"  mean-path diff: mean {rel5.mean():.5f}%  max {rel5.max():.5f}%")
