from flask import Flask, render_template, request, jsonify
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load FAQ dataset
faq = pd.read_csv("faq.csv")

# Remove empty rows
faq = faq.dropna()

# Text preprocessing
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

# Process questions
faq["processed_question"] = faq["question"].apply(preprocess)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")

question_vectors = vectorizer.fit_transform(
    faq["processed_question"]
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():

    user_question = request.json["message"]

    user_question = preprocess(user_question)

    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    best_match = similarity.argmax()

    confidence = similarity[0][best_match]

    if confidence < 0.20:
        return jsonify({
            "answer":
            "I don't have information about that question. Please contact support."
        })

    answer = faq.iloc[best_match]["answer"]

    return jsonify({
        "answer": answer,
        "confidence": round(float(confidence), 2)
    })

if __name__ == "__main__":
    app.run(debug=True)