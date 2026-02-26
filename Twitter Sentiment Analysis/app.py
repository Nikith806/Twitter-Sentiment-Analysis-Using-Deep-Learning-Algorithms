import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

from flask import Flask, render_template, request, redirect, session
import mysql.connector
import pandas as pd
import tensorflow as tf
import pickle
import numpy as np
import re
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = "secretkey123"

# ================= DATABASE CONNECTION =================

db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Nikith123",   # 🔴 CHANGE THIS
    database="sentiment_db"
)

cursor = db.cursor(dictionary=True)

# ================= LOAD MODEL =================

model = tf.keras.models.load_model("model/sentiment_model.h5")

with open("model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 100

# ================= TEXT CLEANING FUNCTION =================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

# ================= HOME =================

@app.route("/")
def home():
    return render_template("index.html")

# ================= ABOUT =================

@app.route("/about")
def about():
    return render_template("about.html")

# ================= REGISTER =================

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":

        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]

        hashed_password = generate_password_hash(password)

        cursor.execute(
            "INSERT INTO users (username, email, password) VALUES (%s, %s, %s)",
            (username, email, hashed_password)
        )
        db.commit()

        return redirect("/login")

    return render_template("register.html")

# ================= LOGIN =================

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        cursor.execute("SELECT * FROM users WHERE username=%s", (username,))
        user = cursor.fetchone()

        if user and check_password_hash(user["password"], password):
            session["username"] = user["username"]
            return redirect("/dashboard")
        else:
            return "Invalid Username or Password"

    return render_template("login.html")

# ================= DASHBOARD =================

@app.route("/dashboard")
def dashboard():
    if "username" in session:
        return render_template("dashboard.html", username=session["username"])
    return redirect("/login")

# ================= MANUAL PREDICTION =================

@app.route("/manual", methods=["GET", "POST"])
def manual():

    if "username" not in session:
        return redirect("/login")

    result = None

    if request.method == "POST":

        tweet = request.form["tweet"]
        cleaned = clean_text(tweet)

        seq = tokenizer.texts_to_sequences([cleaned])
        padded = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=max_len)

        prediction = model.predict(padded, verbose=0)[0][0]

        if prediction < 0.5:
            sentiment = "Negative 😡"
        elif prediction > 0.7:
            sentiment = "Positive 😊"
        else:
            sentiment = "Neutral 😐"

        cursor.execute(
            "INSERT INTO predictions (username, tweet, sentiment) VALUES (%s, %s, %s)",
            (session["username"], tweet, sentiment)
        )
        db.commit()

        result = sentiment

    # Fetch counts for logged-in user
    cursor.execute("""
        SELECT sentiment, COUNT(*) as count
        FROM predictions
        WHERE username=%s
        GROUP BY sentiment
    """, (session["username"],))

    data = cursor.fetchall()

    positive = 0
    negative = 0
    neutral = 0

    for row in data:
        if "Positive" in row["sentiment"]:
            positive = row["count"]
        elif "Negative" in row["sentiment"]:
            negative = row["count"]
        elif "Neutral" in row["sentiment"]:
            neutral = row["count"]

    return render_template(
        "manual.html",
        result=result,
        positive=positive,
        negative=negative,
        neutral=neutral
    )

# ================= LOGOUT =================

@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect("/")
# ================= UPLOAD =================

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if "username" not in session:
        return redirect("/login")

    summary = None

    if request.method == "POST":
        file = request.files["file"]
        if file and file.filename.endswith(".csv"):
            df = pd.read_csv(file, encoding="ISO-8859-1", engine="python")
            df["cleaned"] = df["tweet"].apply(clean_text)
            df["sequence"] = df["cleaned"].apply(lambda x: tokenizer.texts_to_sequences([x])[0])
            df["padded"] = df["sequence"].apply(lambda x: tf.keras.preprocessing.sequence.pad_sequences([x], maxlen=max_len)[0])
            predictions = model.predict(np.array(df["padded"].tolist()))
            df["sentiment"] = predictions.flatten()
            df["sentiment_label"] = df["sentiment"].apply(lambda x: "Positive 😊" if x > 0.7 else ("Negative 😡" if x < 0.5 else "Neutral 😐"))
            
            summary = {
                "positive": len(df[df["sentiment_label"] == "Positive 😊"]),
                "negative": len(df[df["sentiment_label"] == "Negative 😡"]),
                "neutral": len(df[df["sentiment_label"] == "Neutral 😐"])
            }

    return render_template("upload.html", summary=summary)

# ================= ANALYTICS =================
@app.route("/analytics")
def analytics():

    if "username" not in session:
        return redirect("/login")

    cursor.execute("""
        SELECT sentiment, COUNT(*) as count
        FROM predictions
        WHERE username=%s
        GROUP BY sentiment
    """, (session["username"],))

    data = cursor.fetchall()

    positive = 0
    negative = 0
    neutral = 0

    for row in data:
        if "Positive" in row["sentiment"]:
            positive = row["count"]
        elif "Negative" in row["sentiment"]:
            negative = row["count"]
        elif "Neutral" in row["sentiment"]:
            neutral = row["count"]

    total = positive + negative + neutral

    # 🔥 Percentage Calculation
    if total > 0:
        positive_percent = round((positive / total) * 100, 2)
        negative_percent = round((negative / total) * 100, 2)
        neutral_percent = round((neutral / total) * 100, 2)
    else:
        positive_percent = negative_percent = neutral_percent = 0

    return render_template(
        "analytics.html",
        positive=positive,
        negative=negative,
        neutral=neutral,
        total=total,
        positive_percent=positive_percent,
        negative_percent=negative_percent,
        neutral_percent=neutral_percent
    )
# ================ HISTORY =================
@app.route("/history")
def history():

    if "username" not in session:
        return redirect("/login")

    cursor.execute("""
        SELECT id, tweet, sentiment, created_at
        FROM predictions
        WHERE username=%s
        ORDER BY created_at DESC
    """, (session["username"],))

    records = cursor.fetchall()

    return render_template("history.html", records=records)

# ================= DELETE PREDICTION =================

@app.route("/delete/<int:prediction_id>")
def delete_prediction(prediction_id):

    if "username" not in session:
        return redirect("/login")

    cursor.execute(
        "DELETE FROM predictions WHERE id=%s AND username=%s",
        (prediction_id, session["username"])
    )
    db.commit()

    return redirect("/history")

#================== DOWNLOAD  =================
from flask import send_file
import pandas as pd
import io

@app.route("/download")
def download():

    if "username" not in session:
        return redirect("/login")

    cursor.execute("""
        SELECT tweet, sentiment, created_at
        FROM predictions
        WHERE username=%s
        ORDER BY created_at DESC
    """, (session["username"],))

    records = cursor.fetchall()

    df = pd.DataFrame(records)

    # Use UTF-8 with BOM for Excel compatibility
    output = io.BytesIO()
    df.to_csv(output, index=False, encoding="utf-8-sig")
    output.seek(0)

    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name="history.csv"
    )
# ================= ABOUT MODEL =================
@app.route("/about-model")
def about_model():
    if "username" not in session:
        return redirect("/login")
    return render_template("about_model.html")

# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=False)