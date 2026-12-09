"""Sentiment Analyzer — Streamlit demo.

Type a short review and the model says if it sounds positive or negative.
Model: TF-IDF + Logistic Regression, trained on 40 short built-in reviews.
"""

import streamlit as st

from sentiment import predict_sentiment, train_and_evaluate

st.set_page_config(page_title="Sentiment Analyzer", page_icon="😊")
st.title("😊 Sentiment Analyzer")
st.write(
    "Type a short review and find out if it sounds positive or negative. "
    "Built with TF-IDF + Logistic Regression in Python."
)

# Train once and keep the model in memory.
if "model" not in st.session_state:
    model, accuracy, _report = train_and_evaluate()
    st.session_state.model = model
    st.session_state.accuracy = accuracy

st.caption(f"Test accuracy on the built-in demo data: {st.session_state.accuracy:.2f}")

text = st.text_input("Write a short review", "I love this movie")

if st.button("Analyze"):
    if not text.strip():
        st.warning("Type a review first.")
    else:
        result = predict_sentiment(st.session_state.model, text)
        if result == "positive":
            st.success("😊 Positive")
        else:
            st.error("😞 Negative")

st.caption("By Shanyam Kumar — B.Tech CSE (Final Year), Amity University Rajasthan.")
