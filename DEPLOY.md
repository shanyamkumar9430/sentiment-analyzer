# Deploy — Sentiment Analyzer (Render, free tier)

The web demo is `app_web.py`: one page with a text box. It trains the
TF-IDF + Logistic Regression model when the app starts, so there is no
model file to upload.

## Steps

1. Push this repo to GitHub (including `app_web.py`, `render.yaml`,
   `Procfile`, and `requirements-web.txt`).
2. Go to https://dashboard.render.com and sign in (GitHub sign-in works).
3. Click **New +** → **Web Service** → pick the `sentiment-analyzer` repo.
4. Render reads `render.yaml` by itself and fills in the settings:
   - Build command: `pip install -r requirements-web.txt`
   - Start command: `gunicorn app_web:app`
   - Plan: Free
5. Click **Create Web Service**. The first build takes 2–3 minutes.
6. Open the URL Render gives you (something like
   `https://sentiment-analyzer-xxxx.onrender.com`).

## Check it works

- Open the URL — you should see the "Sentiment Analyzer" page.
- Type `I love this product` and submit — it should say **positive**.
- Type `I hate this product` — it should say **negative**.
- `https://<your-url>/health` should return `ok`.

## Notes

- Free tier sleeps after 15 minutes of no traffic. The first visit after
  that takes about 30–60 seconds to wake up — that is normal.
- The model trains on the 40 built-in demo reviews. It is a demo, not
  a production review system — do not present the accuracy as a real
  benchmark.
- If the build fails, check the Render logs: the usual cause is a
  missing file in the repo or a Python version mismatch.
