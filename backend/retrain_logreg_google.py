import pandas as pd
import json
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import re
import string
from datetime import datetime

# === Constants ===
LOG_FILE = "data/factcheck_log.jsonl"
MODEL_PATH = "saved_models/logreg_model.pkl"
VECTORIZER_PATH = "saved_models/vectorizer.pkl"

# === Text Cleaner ===
def preprocess(text):
    text = text.lower()
    text = text.replace("“", "\"").replace("”", "\"").replace("‘", "'").replace("’", "'")
    text = re.sub(rf"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# === Load Dataset from JSONL ===
def load_dataset():
    if not os.path.exists(LOG_FILE):
        print(" Log file not found.")
        return pd.DataFrame()
    
    data = []
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
                claim = preprocess(entry["claim"])
                label = 1 if entry["label"].lower() == "false" else 0
                data.append({"text": claim, "label": label})
            except Exception as e:
                print(" Skipped bad entry:", e)
    
    return pd.DataFrame(data)

# === Retrain Model ===
def retrain():
    df = load_dataset()
    if df.empty:
        print(" No data found. Aborting.")
        return

    print(f" Loaded {len(df)} entries.")
    
    X = df["text"]
    y = df["label"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    report = classification_report(y_test, y_pred)
    print(report)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f" Model and vectorizer saved at {datetime.now()}")

if __name__ == "__main__":
    retrain()

    # Log the run to a file for verification
    with open("retrain_log.txt", "a") as f:
        f.write(f"[✓] Retrained at {datetime.now()}\n")


