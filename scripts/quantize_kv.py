"""Quantize lite_kv/*.onnx to int8 and compare speed/accuracy against fp32."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from onnxruntime.quantization import quantize_dynamic, QuantType

SRC = ROOT / "lite_kv"
OUT = ROOT / "lite_kv_int8"
OUT.mkdir(exist_ok=True)
FILES = ["s1_prefill.onnx", "s1_step.onnx", "s2_step.onnx"]

for name in FILES:
    t0 = time.perf_counter()
    quantize_dynamic(
        str(SRC / name), str(OUT / name),
        weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
        op_types_to_quantize=["MatMul"],
    )
    print(f"{name:16s} { (SRC/name).stat().st_size/1e6:5.1f}MB -> "
          f"{(OUT/name).stat().st_size/1e6:5.1f}MB  ({time.perf_counter()-t0:.1f}s)")

sys.path.insert(0, str(ROOT))
from parity_kv import make_frame, load, run, PRED_LEN  # noqa: E402

df, stamps = make_frame(7)
base = load()
_, z_base = run(base, df, stamps, use_kv=False, samples=1)

for label, kvdir in (("kv fp32", ROOT / "lite_kv"), ("kv int8", OUT)):
    pred = load(str(kvdir))
    _, z = run(pred, df, stamps, use_kv=True, samples=1)
    t, _ = run(pred, df, stamps, use_kv=True, samples=5)
    last = float(df["close"].iloc[-1])
    rel = np.abs(z_base[0, :, 3] - z[0, :, 3]) / last * 100
    print(f"{label:8s} greedy diff vs shipped engine: mean {rel.mean():.4f}% "
          f"max {rel.max():.4f}%   |  5 samples {t:.2f}s")
