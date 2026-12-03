"""Torch-free Kronos forecast engine (ONNX Runtime).

Same maths as ``Kronos.model.KronosPredictor``, but the transformer runs through
onnxruntime instead of PyTorch.  PyTorch alone needs ~560 MB of memory just to
import; this keeps the whole process comfortably under a 512 MB server limit.

The four ONNX graphs in ``lite/`` are exported from the official
``NeoQuasar/Kronos-mini`` + ``NeoQuasar/Kronos-Tokenizer-2k`` weights by
``scripts/export_lite.py``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path(os.environ.get("LITE_MODEL_DIR") or (Path(__file__).parent / "lite"))
FILES = ("enc.onnx", "dec.onnx", "s1.onnx", "s2.onnx")

# Incremental (key/value cached) graphs: prefill once, then one token per step
# instead of re-reading the whole window for every candle.
KV_DIR = Path(os.environ.get("LITE_KV_DIR") or (Path(__file__).parent / "lite_kv"))
KV_FILES = ("s1_prefill.onnx", "s1_step.onnx", "s2_step.onnx")

PRICE_COLS = ["open", "high", "low", "close"]
VOL_COL = "volume"
AMT_COL = "amount"
CODEBOOK_DIM = 20


def available() -> bool:
    """True when the exported graphs are present next to this module."""
    return all((MODEL_DIR / name).exists() for name in FILES)


def _bits(idx_a: np.ndarray, idx_b: np.ndarray, dim: int = CODEBOOK_DIM) -> np.ndarray:
    """``KronosTokenizer.indices_to_bits(half=True)`` in numpy."""
    mask = (1 << np.arange(dim // 2)).astype(np.int64)
    half_a = (idx_a[..., None] & mask) != 0
    half_b = (idx_b[..., None] & mask) != 0
    bits = np.concatenate([half_a, half_b], axis=-1).astype(np.float32) * 2.0 - 1.0
    return (bits * (1.0 / np.sqrt(dim))).astype(np.float32)


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / exp.sum()


def _sample(logits: np.ndarray, temperature: float, top_k: int, top_p: float, rng: np.random.Generator) -> int:
    """``sample_from_logits`` + ``top_k_top_p_filtering`` for one row, in numpy."""
    x = logits.astype(np.float64) / max(float(temperature), 1e-5)
    if top_k and top_k > 0:
        k = min(int(top_k), x.size)
        cut = np.partition(x, -k)[-k]
        x[x < cut] = -np.inf
    elif top_p is not None and top_p < 1.0:
        order = np.argsort(-x)
        probs = _softmax(x[order])
        cumulative = np.cumsum(probs)
        remove = cumulative > top_p
        remove[1:] = remove[:-1]
        remove[0] = False
        x[order[remove]] = -np.inf
    probs = _softmax(x)
    return int(rng.choice(probs.size, p=probs))


def _time_stamps(timestamps) -> np.ndarray:
    """``calc_time_stamps``: minute, hour, weekday, day, month.

    Accepts either a pandas Series of datetimes (what the Kronos predictor
    expects) or a plain DatetimeIndex.
    """
    accessor = timestamps.dt if hasattr(timestamps, "dt") else timestamps
    return np.stack(
        [
            np.asarray(accessor.minute),
            np.asarray(accessor.hour),
            np.asarray(accessor.weekday),
            np.asarray(accessor.day),
            np.asarray(accessor.month),
        ],
        axis=1,
    ).astype(np.float32)


class LitePredictor:
    """Drop-in replacement for ``KronosPredictor`` with the same ``predict`` API."""

    supports_paths = True  # predict(..., return_paths=True) hands back every sample path

    def __init__(self, max_context: int = 2048, clip: float = 5.0, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False  # keeps peak memory lower
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._options = options

        def session(name: str, base: Path = MODEL_DIR) -> "ort.InferenceSession":
            return ort.InferenceSession(
                str(base / name), options, providers=["CPUExecutionProvider"]
            )

        self._session = session
        self.enc = session("enc.onnx")
        self.dec = session("dec.onnx")
        self.kv_ready = all((KV_DIR / name).exists() for name in KV_FILES)
        self._lazy: dict[str, object] = {}
        self.max_context = int(max_context)
        self.clip = float(clip)
        self.rng = np.random.default_rng()

    def _get(self, name: str, base: Path = MODEL_DIR):
        """Open a graph session on first use (keeps the idle footprint small)."""
        key = f"{base.name}/{name}"
        if key not in self._lazy:
            self._lazy[key] = self._session(name, base)
        return self._lazy[key]

    # -- graph helpers ----------------------------------------------------
    def _encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pre, post = self.enc.run(None, {"x": x.astype(np.float32)})
        return pre.astype(np.int64), post.astype(np.int64)

    def _decode(self, pre: np.ndarray, post: np.ndarray) -> np.ndarray:
        return self.dec.run(None, {"bits": _bits(pre, post)})[0]

    def _decode_s1(self, pre: np.ndarray, post: np.ndarray, stamp: np.ndarray):
        logits, context = self._get("s1.onnx").run(
            None,
            {
                "pre": pre.astype(np.int64),
                "post": post.astype(np.int64),
                "stamp": stamp.astype(np.float32),
            },
        )
        return logits, context

    def _decode_s2(self, context: np.ndarray, s1_ids: np.ndarray) -> np.ndarray:
        return self._get("s2.onnx").run(
            None, {"ctx": context.astype(np.float32), "s1": s1_ids.astype(np.int64)}
        )[0]

    def _rollout(self, pre, post, full_stamp, pred_len, batch, T, top_k, top_p, gen_pre, gen_post):
        """Generate with a key/value cache: one prefill, then one token per step."""
        prefill = self._get("s1_prefill.onnx", KV_DIR)
        step1 = self._get("s1_step.onnx", KV_DIR)
        step2 = self._get("s2_step.onnx", KV_DIR)

        initial_len = pre.shape[1]
        raw = prefill.run(
            None,
            {
                "pre": pre.astype(np.int64),
                "post": post.astype(np.int64),
                "stamp": np.ascontiguousarray(full_stamp[:, :initial_len, :]).astype(np.float32),
            },
        )
        out = dict(zip([o.name for o in prefill.get_outputs()], raw))
        logits1 = out["logits"]  # (B, vocab) for the first generated candle
        ctx_row = out["ctxlast"]  # (B, 1, d) context row of the last real candle
        n_layers = (len(out) - 4) // 2
        keys = [out[f"k{i}"] for i in range(n_layers)]
        vals = [out[f"v{i}"] for i in range(n_layers)]
        k2, v2 = out["s2k"], out["s2v"]

        for i in range(pred_len):
            next_pre = np.empty(batch, dtype=np.int64)
            for row in range(batch):
                next_pre[row] = _sample(logits1[row], T, top_k, top_p, self.rng)

            s2_logits, k2, v2 = step2.run(
                ["logits", "nk", "nv"],
                {
                    "s1": next_pre[:, None].astype(np.int64),
                    "ctx": ctx_row.astype(np.float32),
                    "k": k2,
                    "v": v2,
                },
            )
            next_post = np.empty(batch, dtype=np.int64)
            for row in range(batch):
                next_post[row] = _sample(s2_logits[row], T, top_k, top_p, self.rng)

            gen_pre[:, i] = next_pre
            gen_post[:, i] = next_post
            if i + 1 == pred_len:
                break

            pos = initial_len + i
            feeds = {
                "pre": next_pre[:, None].astype(np.int64),
                "post": next_post[:, None].astype(np.int64),
                "stamp": np.ascontiguousarray(full_stamp[:, pos : pos + 1, :]).astype(np.float32),
                "pos": np.array([pos], dtype=np.int64),
            }
            for layer in range(n_layers):
                feeds[f"k{layer}"] = keys[layer]
                feeds[f"v{layer}"] = vals[layer]

            res = step1.run(None, feeds)
            logits1, ctx_row = res[0], res[1]
            keys = list(res[2 : 2 + 2 * n_layers : 2])
            vals = list(res[3 : 2 + 2 * n_layers : 2])
            if keys[0].shape[2] > self.max_context:
                keys = [k[:, :, -self.max_context :] for k in keys]
                vals = [v[:, :, -self.max_context :] for v in vals]

    # -- public API -------------------------------------------------------
    def predict(
        self,
        df: pd.DataFrame,
        x_timestamp: pd.DatetimeIndex,
        y_timestamp: pd.DatetimeIndex,
        pred_len: int,
        T: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        sample_count: int = 1,
        verbose: bool = False,
        return_paths: bool = False,
        use_kv: "bool | None" = None,
    ) -> "pd.DataFrame | np.ndarray":
        """Forecast ``pred_len`` candles ahead.

        All ``sample_count`` paths run in one batched graph pass, which is what
        makes a whole-watchlist scan affordable. With ``return_paths`` the raw
        ``(sample_count, pred_len, 6)`` paths come back instead of their mean,
        so callers keep the same probability/percentile maths as before.

        ``use_kv`` picks the incremental decoder (default: on when the cached
        graphs are installed).  It decodes the same causal transformer, so the
        forecast is unchanged apart from floating-point rounding.
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        if not all(col in df.columns for col in PRICE_COLS):
            raise ValueError(f"Price columns {PRICE_COLS} not found in DataFrame.")

        df = df.copy()
        if VOL_COL not in df.columns:
            df[VOL_COL] = 0.0
        if AMT_COL not in df.columns:
            df[AMT_COL] = df[VOL_COL] * df[PRICE_COLS].mean(axis=1)

        cols = PRICE_COLS + [VOL_COL, AMT_COL]
        if df[cols].isnull().values.any():
            raise ValueError("Input DataFrame contains NaN values in price or volume columns.")

        x_raw = df[cols].values.astype(np.float32)
        x_stamp = _time_stamps(x_timestamp)[None]
        y_stamp = _time_stamps(y_timestamp)[None]

        x_mean, x_std = np.mean(x_raw, axis=0), np.std(x_raw, axis=0)
        x = np.clip((x_raw - x_mean) / (x_std + 1e-5), -self.clip, self.clip)[None]

        batch = max(1, int(sample_count))
        x = np.repeat(x, batch, axis=0)
        x_stamp = np.repeat(x_stamp, batch, axis=0)
        y_stamp = np.repeat(y_stamp, batch, axis=0)

        pre, post = self._encode(x)

        initial_len = x.shape[1]
        total_len = initial_len + pred_len
        full_stamp = np.concatenate([x_stamp, y_stamp], axis=1)

        buf_pre = np.zeros((batch, self.max_context), dtype=np.int64)
        buf_post = np.zeros((batch, self.max_context), dtype=np.int64)
        keep = min(initial_len, self.max_context)
        if keep > 0:
            start = max(0, initial_len - self.max_context)
            buf_pre[:, :keep] = pre[:, start : start + keep]
            buf_post[:, :keep] = post[:, start : start + keep]

        gen_pre = np.zeros((batch, pred_len), dtype=np.int64)
        gen_post = np.zeros((batch, pred_len), dtype=np.int64)

        cached = self.kv_ready if use_kv is None else bool(use_kv)
        if cached:
            self._rollout(
                pre, post, full_stamp, pred_len, batch, T, top_k, top_p, gen_pre, gen_post
            )
            pred_len_done = True
        else:
            pred_len_done = False

        for i in range(0 if pred_len_done else pred_len):
            current = initial_len + i
            window = min(current, self.max_context)
            if current <= self.max_context:
                pre_in, post_in = buf_pre[:, :window], buf_post[:, :window]
            else:
                pre_in, post_in = buf_pre, buf_post

            context_end = current
            context_start = max(0, context_end - self.max_context)
            stamp = np.ascontiguousarray(full_stamp[:, context_start:context_end, :])

            s1_logits, context = self._decode_s1(pre_in, post_in, stamp)

            next_pre = np.empty(batch, dtype=np.int64)
            next_post = np.empty(batch, dtype=np.int64)
            for row in range(batch):
                next_pre[row] = _sample(s1_logits[row, -1], T, top_k, top_p, self.rng)

            # s2 is conditioned on the freshly sampled s1 token.
            s2_logits = self._decode_s2(context, next_pre[:, None])
            for row in range(batch):
                next_post[row] = _sample(s2_logits[row, -1], T, top_k, top_p, self.rng)

            gen_pre[:, i] = next_pre
            gen_post[:, i] = next_post

            if current < self.max_context:
                buf_pre[:, current] = next_pre
                buf_post[:, current] = next_post
            else:
                buf_pre[:, :-1] = buf_pre[:, 1:].copy()
                buf_post[:, :-1] = buf_post[:, 1:].copy()
                buf_pre[:, -1] = next_pre
                buf_post[:, -1] = next_post

        full_pre = np.concatenate([pre, gen_pre], axis=1)
        full_post = np.concatenate([post, gen_post], axis=1)
        context_start = max(0, total_len - self.max_context)
        z = self._decode(
            full_pre[:, context_start:total_len], full_post[:, context_start:total_len]
        )
        z = z.reshape(batch, -1, z.shape[-1])[:, -pred_len:, :]
        z = z * (x_std + 1e-5) + x_mean  # (batch, pred_len, 6) in price units
        if return_paths:
            return z
        return pd.DataFrame(z.mean(axis=0), columns=cols, index=y_timestamp)
