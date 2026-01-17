import streamlit as st
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ======================
# Load model & tokenizer
# ======================
mmodel = tf.keras.models.load_model("Raut.keras")

with open('tokenizer.pkl', 'rb') as file:
    tokenizer = pickle.load(file)

MAX_LEN = 200

# ======================
# UI
# ======================
st.title("🎬 Movie Review Sentiment Prediction")

review = st.text_area("Enter Movie Review")

# ======================
# Prepare input
# ======================
if review.strip() != "":
    sequence = tokenizer.texts_to_sequences([review])
    padded_sequence = pad_sequences(sequence, maxlen=MAX_LEN)

    # ======================
    # Prediction
    # ======================
    prediction = model.predict(padded_sequence)
    prediction_score = prediction[0][0]

    st.write(f"### Sentiment Score: **{prediction_score:.2f}**")

    if prediction_score >= 0.5:
        st.success("✅ Positive Review")
    else:
        st.error("❌ Negative Review")
else:
    st.info("Please enter a movie review to predict sentiment.")
