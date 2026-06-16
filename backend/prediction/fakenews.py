import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import requests
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import pickle
import requests

# ---------------------------
# Load the Saved Logistic Regression Model and TF-IDF Vectorizer
# ---------------------------
with open("backend/saved_models/logreg_model.pkl", "rb") as f:
    logreg_model = pickle.load(f)

with open("backend/saved_models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

 #Google Fact Check API
GOOGLE_FACT_CHECK_API_KEY = "AIzaSyCCxYQAXyznpcVkx9WNXTZehtcnzAgI58E"  # Don't expose your key publicly
FACT_CHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

def check_fact_with_google(query):
    params = {"query": query, "key": GOOGLE_FACT_CHECK_API_KEY}
    response = requests.get(FACT_CHECK_URL, params=params)
    if response.status_code == 200:
        data = response.json()
        if "claims" in data:
            for claim in data["claims"]:
                return claim["claimReview"][0]["textualRating"]
    return None

# Load Fine-Tuned DistilBERT Model
model_path = "backend/saved_models/fake_news_distilbert"
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
distilbert_model = DistilBertForSequenceClassification.from_pretrained(model_path)

def predict_with_distilbert(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = distilbert_model(**inputs)
    prediction = torch.argmax(outputs.logits).item()
    return prediction  # 1 = Fake, 0 = Real

# Hybrid Fake News Detection Function
def hybrid_prediction(text):
    fact_check_result = check_fact_with_google(text)
    
    if fact_check_result:
        print(f"[Google Fact Check API] Found claim match: {fact_check_result}")
        return {
            "source": "FactCheckAPI",
            "label": f"Fact-checked: {fact_check_result}",
            "confidence": None,
        }

    print("[Google Fact Check API] No claim match found. Using ML models...")

    # Fallback to ML models
    tfidf_features = vectorizer.transform([text])
    logreg_pred = logreg_model.predict(tfidf_features)[0]
    logreg_confidence = max(logreg_model.predict_proba(tfidf_features)[0])
    print(f"[LogReg] Prediction: {logreg_pred}, Confidence: {logreg_confidence:.2f}")
    
    if logreg_confidence < 0.8:
        distilbert_pred = predict_with_distilbert(text)
        print(f"[DistilBERT] Prediction: {distilbert_pred}")
        return {
            "source": "DistilBERT",
            "label": "Fake" if distilbert_pred == 1 else "Real",
            "confidence": None  # Optional: You can add a placeholder or a dummy confidence here
        }

    return {
        "source": "Logistic Regression",
        "label": "Fake" if logreg_pred == 1 else "Real",
        "confidence": round(logreg_confidence * 100, 2)  # convert to percentage
    }







