import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
model = load_model("sentiment_model.keras")

with open("tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

max_length = 50
labels = ["negative", "neutral", "positive"]

st.title("Tweet Sentiment Analysis")
st.write("Enter a tweet to predict its sentiment.")

tweet = st.text_area("Enter your tweet:")

if st.button("Predict Sentiment"):
    if tweet.strip():
        sequence = tokenizer.texts_to_sequences([tweet])
        padded = pad_sequences(
            sequence, maxlen=max_length, padding="post"
        )

        prediction = model.predict(padded, verbose=0)
        predicted_label = labels[np.argmax(prediction)]

        st.success(f"Predicted Sentiment: {predicted_label.title()}")
    else:
        st.warning("Please enter a tweet.")