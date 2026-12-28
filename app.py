
import streamlit as st
import pickle
import numpy as np
import time

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load trained model
model = load_model("sentiment_model.keras")

# Load tokenizer
with open("tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

max_length = 50
labels = ["negative", "neutral", "positive"]

# Streamlit interface
st.title("Tweet Sentiment Analysis")
st.write(
    "Enter a tweet below to predict its sentiment "
    "using a trained Bidirectional LSTM model."
)

tweet = st.text_area("Enter your tweet:")

if st.button("Predict Sentiment"):

    if tweet.strip():

        # Start measuring processing time
        start_time = time.perf_counter()

        # Convert text into sequences
        sequence = tokenizer.texts_to_sequences([tweet])

        # Pad sequence
        padded = pad_sequences(
            sequence,
            maxlen=max_length,
            padding="post"
        )

        # Predict sentiment
        prediction = model.predict(padded, verbose=0)

        # Calculate latency
        latency = (time.perf_counter() - start_time) * 1000

        # Get predicted class and confidence
        predicted_index = int(np.argmax(prediction))
        predicted_label = labels[predicted_index]
        confidence = float(prediction[0][predicted_index]) * 100

        # Display results
        st.success(f"Predicted Sentiment: {predicted_label.title()}")
        st.metric("Prediction Confidence", f"{confidence:.2f}%")
        st.metric("Prediction Time", f"{latency:.2f} ms")

        st.write("### Prediction Probabilities")

        for i, label in enumerate(labels):
            st.write(f"{label.title()}: {prediction[0][i] * 100:.2f}%")

    else:
        st.warning("Please enter a tweet before predicting.")
