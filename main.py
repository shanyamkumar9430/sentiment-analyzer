"""Sentiment Analyzer CLI.

Usage:
    python main.py train
    python main.py predict "I love this product"
"""

import argparse

from sentiment import predict_sentiment, train_and_evaluate


def main():
    parser = argparse.ArgumentParser(description="Sentiment analyzer")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="Train and evaluate the model")
    predict_parser = sub.add_parser("predict", help="Predict one sentence")
    predict_parser.add_argument("text", help="Text to classify")

    args = parser.parse_args()
    # Train first in both cases: the model is small and trains in seconds.
    model, accuracy, report = train_and_evaluate()
    print(f"Test accuracy: {accuracy:.2f}")
    print(report)

    if args.command == "predict":
        print(f"'{args.text}' -> {predict_sentiment(model, args.text)}")


if __name__ == "__main__":
    main()
