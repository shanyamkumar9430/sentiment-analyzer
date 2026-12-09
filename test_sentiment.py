"""Tests for sentiment.py. Run: python -m unittest test_sentiment.py -v"""

import unittest

from sentiment import build_model, predict_sentiment, train_and_evaluate
from data import get_texts_and_labels


class TestSentiment(unittest.TestCase):
    def test_train_and_evaluate(self):
        _model, accuracy, _report = train_and_evaluate()
        # Small dataset, so we only check it learns something useful.
        self.assertGreaterEqual(accuracy, 0.5)

    def test_predict_known_sentences(self):
        texts, labels = get_texts_and_labels()
        model = build_model()
        model.fit(texts, labels)  # train on all data for this check
        self.assertEqual(predict_sentiment(model, "I love this movie"), "positive")
        self.assertEqual(predict_sentiment(model, "I hate this movie"), "negative")


if __name__ == "__main__":
    unittest.main()
