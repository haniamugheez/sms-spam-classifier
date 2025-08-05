from flask import Flask, render_template, request
import joblib
import string
import re

from sklearn.feature_extraction.text import CountVectorizer

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def preprocess(text):
    # Basic preprocessing: lowercase, remove punctuation
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        message = request.form["message"]
        processed = preprocess(message)
        vectorized = vectorizer.transform([processed])
        prediction = model.predict(vectorized)[0]
        result = "Spam" if prediction == 1 else "Not Spam"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
