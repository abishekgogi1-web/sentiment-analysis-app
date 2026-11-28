import re
import pickle
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Must match training configuration
MAX_LENGTH = 150

# Load model and tokenizer once when the server starts
model = tf.keras.models.load_model("model/sentiment_model.keras")
with open("model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def predict_sentiment(review_text):
    cleaned = clean_text(review_text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH, padding="post", truncating="post")
    
    probability = float(model.predict(padded, verbose=0)[0][0])
    
    if probability >= 0.5:
        label = "Positive"
        confidence = round(probability * 100, 2)
    else:
        label = "Negative"
        confidence = round((1 - probability) * 100, 2)
        
    return label, confidence

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    review_text = ""

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if review_text:
            prediction, confidence = predict_sentiment(review_text)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        review_text=review_text
    )

if __name__ == "__main__":
    app.run(debug=True)