import re
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from sklearn.metrics import classification_report, confusion_matrix

# Configuration constants
VOCAB_SIZE = 10000
MAX_LENGTH = 150
EMBEDDING_DIM = 64

def clean_text(text):
    """Lowercases text, strips HTML tags, and removes non-alphabetic characters."""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

# 1. Load dataset (Using IMDB reviews dataset; decode integer indices back to raw text)
(x_train_raw, y_train), (x_test_raw, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
word_index = imdb.get_word_index()
reverse_word_index = {v + 3: k for k, v in word_index.items()}
reverse_word_index[0], reverse_word_index[1], reverse_word_index[2] = "", "", ""

def decode_review(encoded_review):
    return " ".join([reverse_word_index.get(i, "") for i in encoded_review])

train_texts = [clean_text(decode_review(r)) for r in x_train_raw]
test_texts = [clean_text(decode_review(r)) for r in x_test_raw]

# 2. Tokenization & Sequence Padding
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(train_texts)

X_train = pad_sequences(tokenizer.texts_to_sequences(train_texts), maxlen=MAX_LENGTH, padding="post", truncating="post")
X_test = pad_sequences(tokenizer.texts_to_sequences(test_texts), maxlen=MAX_LENGTH, padding="post", truncating="post")

# 3. Build Deep Learning Model (Embedding -> BiLSTM -> Dense Classifier)
model = Sequential([
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM, input_length=MAX_LENGTH),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")  # Binary classification: 0 = Negative, 1 = Positive
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# 4. Train the Model
model.fit(
    X_train, y_train,
    epochs=4,
    batch_size=128,
    validation_split=0.2
)

# 5. Evaluate Model Performance
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs >= 0.5).astype(int)

print(f"\nTest Accuracy: {accuracy:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 6. Save Model & Tokenizer for Flask Inference
import os
os.makedirs("model", exist_ok=True)
model.save("model/sentiment_model.keras")
with open("model/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Model and tokenizer saved successfully.")