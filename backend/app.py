from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import string
import joblib
import requests
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import json
from datetime import datetime
import certifi


app = Flask(__name__)
CORS(app)

# Load ML models
logistic_model = joblib.load("../models/logistic_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

# Load DistilBERT model
distilbert_model = DistilBertForSequenceClassification.from_pretrained("saved_models/fake_news_distilbert")
tokenizer = DistilBertTokenizer.from_pretrained("saved_models/fake_news_distilbert")

# Google Fact Check API key
#Google Fact Check API
import os

FACT_CHECK_API_KEY = os.getenv("GOOGLE_API_KEY")

# === Text Utilities ===
def preprocess_input(text):
    text = text.lower()
    text = text.replace("“", "\"").replace("”", "\"")
    text = text.replace("‘", "'").replace("’", "'")
    text = re.sub(rf"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# === ML Prediction ===
def predict_with_logistic(text):
    X = vectorizer.transform([text])
    prediction = logistic_model.predict(X)[0]
    prob = logistic_model.predict_proba(X).max() * 100
    label = "Fake" if prediction == 1 else "Real"
    return label, round(prob, 2)


def predict_with_distilbert(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = distilbert_model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs).item()
    confidence = probs[0][pred].item() * 100
    label = "Real" if pred == 1 else "Fake"
    return label, round(confidence, 2)

# === Google Fact Check API ===
from fuzzywuzzy import fuzz

def query_fact_check_api(text):
    raw_query = text.strip()
    if raw_query.startswith(("\"", "'")) and raw_query.endswith(("\"", "'")):
        raw_query = raw_query[1:-1]

    print("[Google API] Sending query:", repr(raw_query))
    url = (
        f"https://factchecktools.googleapis.com/v1alpha1/claims:search"
        f"?key={FACT_CHECK_API_KEY}&query={raw_query}&languageCode=en"
    )
    try:
        response = requests.get(url, verify=certifi.where())
        print("[Google API] Status Code:", response.status_code)
        data = response.json()
        print("[Google API] Raw Response:", data)

        best_match = None
        highest_score = 0

        for claim in data.get("claims", []):
            claim_text = claim.get("text", "")
            score = fuzz.partial_ratio(raw_query.lower(), claim_text.lower())

            print(f"[FuzzyMatch] Score: {score} | Claim: {claim_text}")

            if score > highest_score and score > 70:  # adjust threshold if needed
                best_match = claim
                highest_score = score

        if best_match:
            claim_review = best_match.get("claimReview", [{}])[0]

            textual_rating = claim_review.get("textualRating", "Unrated")
            review_url = claim_review.get("url", "")
            publisher = claim_review.get("publisher", {}).get("name", "Unknown")
            review_text = claim_review.get("title", "")

            review_string = f"Claim: {best_match.get('text', '')} — {textual_rating} - {review_text}"

            return {
                "label": textual_rating,
                "link": review_url,
                "source": publisher,
                "review": review_string,
                "confidence": None
            }

        return None
    except Exception as e:
        print("[Google API] Error:", e)
        return None


# === Main API route ===
@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    original_text = data.get("text", "")
    print("[API] Received:", repr(original_text))

    cleaned_text = preprocess_input(original_text)
    print("[Hybrid] Received Text:", cleaned_text)

    # 1. Try Google Fact Check API
    fact_check = query_fact_check_api(original_text)
    if fact_check:
        print("[API Result]", fact_check)

        # ✅ Store successful fact check result
        try:
            log_entry = {
                "claim": original_text,
                "label": "False" if "fake" in fact_check["label"].lower() else "True",
                "source": fact_check.get("source", ""),
                "link": fact_check.get("link", ""),
                "time": str(datetime.now())
            }
            with open("data/factcheck_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception as e:
            print("⚠️ Logging failed:", e)

        return jsonify({
            "label": str(fact_check["label"]),
            "source": str(fact_check["source"]),
            "confidence": float(fact_check["confidence"]) if fact_check["confidence"] is not None else None,
            "link": str(fact_check["link"]),
            "review": str(fact_check["review"])
        })

    # 2. Use Logistic Regression if no match found
    label, confidence = predict_with_logistic(cleaned_text)
    print(f"[LogReg] Prediction: {label} | Confidence: {confidence}%")

    if confidence < 80:
        # 3. Fall back to DistilBERT if low confidence
        label, confidence = predict_with_distilbert(original_text)
        print(f"[DistilBERT] Prediction: {label} | Confidence: {confidence}%")
        return jsonify({
            "label": str(label),
            "confidence": float(confidence),
            "source": "DistilBERT"
        })

    return jsonify({
        "label": str(label),
        "confidence": float(confidence),
        "source": "Logistic Regression"
    })

if __name__ == "__main__":
    print(" Starting Flask server on http://127.0.0.1:5000 ...")
    app.run(debug=True)



