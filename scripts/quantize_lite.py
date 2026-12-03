"""Quantize lite/*.onnx to int8 and check the outputs still match fp32."""
import sys, time, shutil
from pathlib import Path

sys.path.insert(0, "/workspace/chats/eb78fd70027f0966ea822a03/files/sukuna-render")
import numpy as np
from onnxruntime.quantization import quantize_dynamic, QuantType

SRC = Path("/workspace/chats/eb78fd70027f0966ea822a03/files/sukuna-render/lite")
OUT = Path("/workspace/chats/eb78fd70027f0966ea822a03/lite_int8")
OUT.mkdir(exist_ok=True)

FILES = ["enc.onnx", "dec.onnx", "s1.onnx", "s2.onnx"]

for name in FILES:
    src = SRC / name
    dst = OUT / name
    t0 = time.perf_counter()
    quantize_dynamic(
        str(src), str(dst),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        op_types_to_quantize=["MatMul"],
    )
    print(f"{name:9s} {src.stat().st_size/1e6:6.1f}MB -> {dst.stat().st_size/1e6:6.1f}MB"
          f"  ({time.perf_counter()-t0:.1f}s)")

# ---- parity check on real inputs -------------------------------------
import onnxruntime as ort

def sess(path, threads=1):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    o.enable_mem_pattern = False
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])

rng = np.random.default_rng(0)
B, L = 1, 300
pre = rng.integers(0, 2048, (B, L)).astype(np.int64)
post = rng.integers(0, 2048, (B, L)).astype(np.int64)
stamp = rng.random((B, L, 5)).astype(np.float32)

for name in ["s1.onnx"]:
    a = sess(SRC / name)
    b = sess(OUT / name)
    inputs = {"pre": pre, "post": post, "stamp": stamp}
    ta = time.perf_counter(); la, ca = a.run(None, inputs); t_fp32 = time.perf_counter() - ta
    tb = time.perf_counter(); lb, cb = b.run(None, inputs); t_int8 = time.perf_counter() - tb
    diff = np.abs(la - lb)
    cos = float(np.dot(la.ravel(), lb.ravel()) /
                (np.linalg.norm(la) * np.linalg.norm(lb)))
    print(f"\n{name}: fp32 {t_fp32*1000:.0f}ms  int8 {t_int8*1000:.0f}ms  speedup {t_fp32/t_int8:.2f}x")
    print(f"  logits cosine {cos:.6f}  max|diff| {diff.max():.4f}  mean|diff| {diff.mean():.5f}")
    print(f"  context cosine {float(np.dot(ca.ravel(), cb.ravel())/(np.linalg.norm(ca)*np.linalg.norm(cb))):.6f}")
