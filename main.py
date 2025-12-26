# =======================
# Imports & Model
# =======================
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# Load model
model = load_model("SIMPLE_RNN_imdb.h5")

# Load IMDB word index
word_index = imdb.get_word_index()

# =======================
# Helper
# =======================
def preprocess_text(text):
    words = text.lower().split()
    encoded = [word_index.get(word, 2) + 3 for word in words]
    return sequence.pad_sequences([encoded], maxlen=500)

# =======================
# Page Config
# =======================
st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# =======================
# Custom CSS (🔥🔥🔥)
# =======================
st.markdown("""
<style>

/* Page background */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top, #0f172a, #020617 70%);
    color: #e5e7eb;
}

/* Title */
.title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 6px;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 40px;
    font-size: 16px;
}

/* Card */
.card {
    background: linear-gradient(145deg, #020617, #020617);
    padding: 28px;
    border-radius: 22px;
    border: 1px solid rgba(148,163,184,0.15);
    box-shadow: 0 20px 40px rgba(0,0,0,0.6);
}

/* Textarea */
.stTextArea textarea {
    background-color: #020617;
    color: #e5e7eb;
    border-radius: 16px;
    border: 1px solid #334155;
    padding: 14px;
    font-size: 15px;
}

.stTextArea textarea:focus {
    border: 1px solid #22c55e;
    box-shadow: 0 0 12px rgba(34,197,94,0.5);
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #22c55e, #16a34a);
    color: white;
    font-size: 18px;
    border-radius: 16px;
    padding: 0.6em 1.6em;
    border: none;
    margin-top: 20px;
    transition: all 0.2s ease;
}

.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px rgba(34,197,94,0.7);
}

/* Result badge */
.badge {
    font-size: 28px;
    font-weight: 700;
    text-align: center;
    margin-top: 25px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)

# =======================
# Header
# =======================
st.markdown("<div class='title'>🎬 IMDB Movie Review Sentiment</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered sentiment analysis using a Simple RNN</div>", unsafe_allow_html=True)

# =======================
# Input Card
# =======================
st.markdown("<div class='card'>", unsafe_allow_html=True)

review = st.text_area(
    "✍️ Enter your movie review",
    height=180,
    placeholder="This movie was absolutely fantastic with brilliant acting and a powerful storyline..."
)

st.markdown("</div>", unsafe_allow_html=True)

# =======================
# Analyze Button
# =======================
if st.button("🔍 Analyze Sentiment"):

    if review.strip() == "":
        st.warning("⚠️ Please enter a movie review.")
    else:
        with st.spinner("Analyzing sentiment..."):
            processed = preprocess_text(review)
            prediction = model.predict(processed)[0][0]

        # Result logic
        if prediction > 0.5:
            sentiment = "POSITIVE 😊"
            color = "#22c55e"
            confidence = prediction
        else:
            sentiment = "NEGATIVE 😞"
            color = "#ef4444"
            confidence = 1 - prediction

        # =======================
        # Result Display
        # =======================
        st.markdown(
            f"<div class='badge' style='color:{color};'>Sentiment: {sentiment}</div>",
            unsafe_allow_html=True
        )

        st.progress(float(confidence))
        st.markdown(
            f"<p style='text-align:center;'>Confidence: <b>{confidence*100:.2f}%</b></p>",
            unsafe_allow_html=True
        )

else:
    st.info("ℹ️ Enter a review and click **Analyze Sentiment**")

# =======================
# Footer
# =======================
st.markdown("<div class='footer'>Built with ❤️ using Streamlit & TensorFlow</div>", unsafe_allow_html=True)
