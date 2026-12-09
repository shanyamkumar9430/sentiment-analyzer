"""Sentiment analyzer: TF-IDF + Logistic Regression.

Steps:
1. Turn text into numbers with TF-IDF (words that are common
   in one review but rare in others get a high score).
2. Train a Logistic Regression classifier on those numbers.
3. Predict "positive" (1) or "negative" (0) for new text.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data import get_texts_and_labels


def build_model():
    """Create the TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def train_and_evaluate():
    """Train on 75% of the data, test on the other 25%.

    Returns (model, accuracy, report_text).
    """
    texts, labels = get_texts_and_labels()
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = build_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=["negative", "positive"]
    )
    return model, accuracy, report


def predict_sentiment(model, text):
    """Return 'positive' or 'negative' for one piece of text."""
    prediction = model.predict([text])[0]
    return "positive" if prediction == 1 else "negative"
