import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import requests
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load dataset
print("Script started...")

fake_df = pd.read_csv("backend/data/Fake.csv")
true_df = pd.read_csv("backend/data/True.csv")

# Assign labels
fake_df['label'] = 1  # Fake
true_df['label'] = 0  # Real

# Combine datasets
df = pd.concat([fake_df, true_df]).reset_index(drop=True)

# Shuffle dataset
df = df.sample(frac=1).reset_index(drop=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"Training Data Shape: {X_train_tfidf.shape}")
print(f"Testing Data Shape: {X_test_tfidf.shape}")

# Train Logistic Regression Model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

logreg_model = LogisticRegression()
logreg_model.fit(X_train_tfidf, y_train)

# Predict on test data
y_pred = logreg_model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred))

import pickle

# Save Logistic Regression Model
with open("logreg_model.pkl", "wb") as f:
    pickle.dump(logreg_model, f)

# Save TF-IDF Vectorizer
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and Vectorizer saved successfully!")
