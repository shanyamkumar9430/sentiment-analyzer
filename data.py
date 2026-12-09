"""Small built-in labelled dataset for the sentiment analyzer.

20 positive and 20 negative short reviews. The sentences reuse
the same sentiment words (love, great, hate, terrible, ...) in
different combinations, so the model can learn the words that
signal positive or negative — instead of memorising one sentence.

It is deliberately small so the project runs in seconds. A real
project would load a larger dataset from a file.
"""

POSITIVE_WORDS = ["love", "great", "amazing", "excellent", "happy", "wonderful", "best", "fantastic"]
NEGATIVE_WORDS = ["hate", "terrible", "worst", "awful", "unhappy", "disappointing", "bad", "boring"]
TOPICS = ["movie", "food", "phone", "book", "product", "service", "day", "song", "hotel", "course"]

DATA = [
    # Positive (label 1) — sentiment word + topic, varied wording
    ("I love this movie", 1),
    ("The food was great", 1),
    ("This phone is amazing", 1),
    ("An excellent book, I love it", 1),
    ("I am happy with this product", 1),
    ("Wonderful service, the best experience", 1),
    ("Fantastic day, everything was great", 1),
    ("This song is amazing and wonderful", 1),
    ("Great hotel, excellent service", 1),
    ("The course was fantastic, I love it", 1),
    ("I love the food here, it is great", 1),
    ("Amazing product, the best I have used", 1),
    ("Excellent movie, wonderful story", 1),
    ("I am happy, this is fantastic", 1),
    ("Great book, amazing story", 1),
    ("The service was wonderful and excellent", 1),
    ("Best phone ever, I love it", 1),
    ("Fantastic food, great taste", 1),
    ("I love this song, it is wonderful", 1),
    ("Happy with the course, excellent teacher", 1),
    # Negative (label 0)
    ("I hate this movie", 0),
    ("The food was terrible", 0),
    ("This phone is the worst", 0),
    ("An awful book, I hate it", 0),
    ("I am unhappy with this product", 0),
    ("Disappointing service, the worst experience", 0),
    ("Boring day, everything was bad", 0),
    ("This song is terrible and boring", 0),
    ("Bad hotel, awful service", 0),
    ("The course was disappointing, I hate it", 0),
    ("I hate the food here, it is terrible", 0),
    ("Awful product, the worst I have used", 0),
    ("Terrible movie, boring story", 0),
    ("I am unhappy, this is awful", 0),
    ("Bad book, terrible story", 0),
    ("The service was awful and disappointing", 0),
    ("Worst phone ever, I hate it", 0),
    ("Disappointing food, bad taste", 0),
    ("I hate this song, it is boring", 0),
    ("Unhappy with the course, terrible teacher", 0),
]


def get_texts_and_labels():
    """Return (texts, labels) as two lists."""
    texts = [text for text, _label in DATA]
    labels = [label for _text, label in DATA]
    return texts, labels
