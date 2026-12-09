"""Sentiment Analyzer — small web demo.

A tiny Flask page: type a sentence, get "positive" or "negative".
The model trains on the built-in 40-review dataset when the app
starts, so there is no model file to download.

Run locally:
    pip install -r requirements-web.txt
    python app_web.py
Then open http://127.0.0.1:5000
"""

import os

from flask import Flask, render_template_string, request

from sentiment import build_model, predict_sentiment, train_and_evaluate

app = Flask(__name__)

# Train once at startup — the dataset is small, this takes seconds.
model, accuracy, _report = train_and_evaluate()
print(f"Model trained. Test accuracy: {accuracy:.2f}")

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sentiment Analyzer</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 600px; margin: 60px auto; padding: 0 20px; }
        textarea { width: 100%; min-height: 90px; padding: 12px; font-size: 15px; }
        button { margin-top: 12px; padding: 12px 22px; font-size: 15px; cursor: pointer; }
        .result { margin-top: 20px; padding: 16px; border-radius: 8px; font-size: 18px; }
        .positive { background: #dcfce7; }
        .negative { background: #fee2e2; }
        .note { color: #666; font-size: 13px; margin-top: 30px; }
    </style>
</head>
<body>
    <h1>Sentiment Analyzer</h1>
    <p>Type a sentence and find out if it sounds positive or negative.</p>
    <form method="POST">
        <textarea name="text" placeholder="I love this product..." required>{{ text }}</textarea>
        <br>
        <button type="submit">Check sentiment</button>
    </form>
    {% if result %}
    <div class="result {{ result }}">
        <strong>{{ result }}</strong> — "{{ text }}"
    </div>
    {% endif %}
    <p class="note">TF-IDF + Logistic Regression, trained on 40 short built-in reviews.
    Test accuracy: {{ accuracy }}. A demo, not a real review system.</p>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    text = ""
    result = None
    if request.method == "POST":
        text = request.form.get("text", "").strip()
        if text:
            result = predict_sentiment(model, text)
    return render_template_string(
        PAGE, text=text, result=result, accuracy=f"{accuracy:.2f}"
    )


@app.route("/health")
def health():
    return "ok"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
