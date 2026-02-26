import pandas as pd
import numpy as np
import re
import pickle
import tensorflow as tf

from sklearn.model_selection import train_test_split

# =========================
# 1️⃣ Load Dataset
# =========================

print("Loading dataset...")

df = pd.read_csv(
    "training.csv",
    encoding="latin-1",
    header=None
)

df.columns = ["sentiment", "id", "date", "query", "user", "tweet"]

# Keep only required columns
df = df[["sentiment", "tweet"]]

# Convert labels: 0 = negative, 4 = positive → 1
df["sentiment"] = df["sentiment"].replace(4, 1)

# =========================
# 2️⃣ Reduce Dataset Size (Faster Training)
# =========================

df = df.sample(100000, random_state=42)

# =========================
# 3️⃣ Clean Text
# =========================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

df["tweet"] = df["tweet"].apply(clean_text)

# =========================
# 4️⃣ Split Data
# =========================

X = df["tweet"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 5️⃣ Tokenization
# =========================

max_words = 50000
max_len = 100

tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = tf.keras.preprocessing.sequence.pad_sequences(
    X_train_seq, maxlen=max_len
)
X_test_pad = tf.keras.preprocessing.sequence.pad_sequences(
    X_test_seq, maxlen=max_len
)

# =========================
# 6️⃣ Build LSTM Model
# =========================

print("Building model...")

model = tf.keras.models.Sequential([
    tf.keras.layers.Embedding(max_words, 128, input_length=max_len),
    tf.keras.layers.LSTM(128),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    loss="binary_crossentropy",
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=["accuracy"]
)

# =========================
# 7️⃣ Train Model
# =========================

print("Training model...")

model.fit(
    X_train_pad,
    y_train,
    epochs=3,
    batch_size=128,
    validation_data=(X_test_pad, y_test)
)

# =========================
# 8️⃣ Save Model & Tokenizer
# =========================

print("Saving model...")

model.save("sentiment_model.h5")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Training Completed Successfully!")