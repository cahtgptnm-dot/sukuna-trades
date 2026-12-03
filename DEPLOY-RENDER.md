# Deploying Sukuna Trades on Render (free)

The app is already built for this: the forecast engine is exported to ONNX
(`lite/*.onnx`) so the server runs without PyTorch and stays under ~320 MB,
inside Render's free 512 MB instance.

## What you need

1. A free GitHub account (holds the code Render downloads).
2. A free Render account (no credit card needed for the Free plan).

## Steps

1. Create a **public** GitHub repository, e.g. `sukuna-trades`.
2. Push this folder to it (or let the agent do it with a GitHub token).
3. In Render: **New → Web Service → Public Git repository**, paste the repo URL.
4. Name it, choose the **Free** instance type.
5. Set one environment variable:
   - `APP_ACCESS_TOKEN` = your private key (the app only opens with `?t=<key>`).
6. Deploy. First build takes ~2 minutes.
7. The app lives at `https://<service-name>.onrender.com/?t=<key>`.

## Notes

- Free services sleep after 15 minutes idle; the first open afterwards takes
  about a minute to wake, then it is normal speed.
- `/tmp/state` is not persistent: the watchlist, saved settings and scoreboard
  reset when Render restarts or redeploys the service. The access key lives in
  the environment variable, so your link keeps working.
- The code in the repo is public; your key, watchlist and signals are not.
- To rotate the key, change `APP_ACCESS_TOKEN` and redeploy.

## Local check

```bash
pip install -r requirements-lite.txt
APP_ACCESS_TOKEN=test uvicorn app:app --port 3000
```
