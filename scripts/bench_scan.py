"""Time one full cold scan of the watchlist with the current env settings."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app

t0 = time.time()
result = app.scan_watchlist("1h", "mini", 5, 0)
secs = time.time() - t0
calls = [(i["symbol"], i["action"]) for i in result["items"] if i["action"] != "WAIT"]
print(f"threads={app.MODEL_THREADS} workers={app.SCAN_WORKERS} fetchers={app.FETCH_WORKERS} "
      f"scanned={result['scanned']} failed={len(result['failed'])} time={secs:.1f}s "
      f"calls={calls}", flush=True)

t0 = time.time()
again = app.scan_watchlist("1h", "mini", 5, 0)
print(f"repeat scan (warm cache): {time.time() - t0:.2f}s, same items={len(again['items'])}",
      flush=True)
