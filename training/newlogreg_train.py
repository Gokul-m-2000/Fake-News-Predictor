# import pandas as pd

# # Load datasets
# real_df = pd.read_csv("backend/data/Fake.csv")
# fake_df = pd.read_csv("backend/data/True.csv")

# # Add labels
# real_df["label"] = 0  # Real
# fake_df["label"] = 1  # Fake

# # Merge datasets
# df = pd.concat([real_df, fake_df], ignore_index=True)

# # Shuffle the merged dataset
# df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# # Optional: Save the merged dataset
# df.to_csv("backend/data/merged_news.csv", index=False)

# print("✅ Dataset merged and saved.")
import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import resample
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import joblib
import os

# Make sure these NLTK downloads are available
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Load data
df = pd.read_csv("backend/data/merged_news.csv")

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)  # remove links
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)  # remove punctuation
    text = re.sub(r'\d+', '', text)  # remove numbers
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra spaces
    tokens = text.split()
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

df["text"] = df["text"].apply(clean_text)

# Balance dataset
min_count = min(len(df[df.label == 0]), len(df[df.label == 1]))
real = resample(df[df.label == 1], replace=False, n_samples=min_count, random_state=42)
fake = resample(df[df.label == 0], replace=False, n_samples=min_count, random_state=42)
balanced_df = pd.concat([real, fake])

# Shuffle dataset
balanced_df = balanced_df.sample(frac=1, random_state=42)

# Split data
X = balanced_df["text"]
y = balanced_df["label"]

# Vectorize
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Save model & vectorizer
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/logistic_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("✅ Model trained and saved.")

