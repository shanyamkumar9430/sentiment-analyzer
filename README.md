# Sentiment Analyzer

A small NLP project that classifies short text as **positive** or **negative** using TF-IDF + Logistic Regression (scikit-learn).

## What it does

- Trains on a small built-in dataset of 40 labelled reviews (20 positive, 20 negative) that reuse the same sentiment words in different sentences
- Splits the data into train (75%) and test (25%) sets
- Prints accuracy and a classification report
- Predicts the sentiment of any sentence you type

## How to install

```bash
git clone https://github.com/shanyamkumar9430/sentiment-analyzer
cd sentiment-analyzer
pip install -r requirements.txt
```

## How to run

```bash
python main.py train
python main.py predict "I love this product"
```

Example output:

```
Test accuracy: 1.00
              precision    recall  f1-score   support

    negative       1.00      1.00      1.00         5
    positive       1.00      1.00      1.00         5

    accuracy                           1.00        10
'I love this product' -> positive
```

> Accuracy is 1.00 here only because the 40 demo reviews reuse the same sentiment words (love, great, hate, terrible, …) — the model is really just learning those words. Treat it as a pipeline demo, not a benchmark: a real sentiment model needs varied, real-world text.

## How to run the tests

```bash
python -m unittest test_sentiment.py -v
```

## What I learned

- TF-IDF turns text into numbers: words that are common in one text but rare in others get a high score.
- A `Pipeline` keeps the vectorizer and the classifier together, so training and prediction use the same steps.
- Always split data into train and test sets — accuracy on training data alone tells you nothing.
- A tiny dataset is fine for learning the pipeline, but a real model needs much more data.
