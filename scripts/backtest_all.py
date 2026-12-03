"""Backtest every ticker in the watchlist and rank what has actually worked.

Usage:
    python scripts/backtest_all.py [interval] [samples] [windows] [shard] [of]

Example — daily candles, 2 samples, 8 windows, third of three shards:
    python scripts/backtest_all.py 1d 2 8 0 3

Each shard writes state/backtest_shard<N>.json. Merge the shards afterwards for
the ranking. Results are also printed as one line per ticker.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402  (loads the model; no alert watcher in this process)


def main() -> None:
    interval = sys.argv[1] if len(sys.argv) > 1 else "1d"
    samples = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    windows = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    shard = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    of = int(sys.argv[5]) if len(sys.argv) > 5 else 1

    symbols = [s for i, s in enumerate(app.watchlist()) if i % of == shard]
    results: list[dict] = []
    out = Path(f"state/backtest_shard{shard}.json")

    for n, symbol in enumerate(symbols, 1):
        started = time.time()
        try:
            result = app.simulate_backtest(symbol, interval, "mini", samples, windows)
        except Exception as exc:  # keep going; one bad ticker must not stop the run
            print(f"[{shard}] {n}/{len(symbols)} {symbol} ERROR {exc}", flush=True)
            continue
        results.append(result)
        print(
            f"[{shard}] {n}/{len(symbols)} {symbol:6} called={result['called']:>2}/{result['windows']:<2} "
            f"calls_hit={result['hit_rate']} raw_hit={result['forecast_hit_rate']} "
            f"base={result['base_rate']} ({time.time() - started:.0f}s)",
            flush=True,
        )
        out.write_text(json.dumps(results, indent=2))

    print(f"[{shard}] DONE {len(results)}/{len(symbols)} tickers", flush=True)


if __name__ == "__main__":
    main()
