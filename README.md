# Fake News Detection & Fact Verification System

## Overview

This project is a hybrid fake news detection and fact-verification platform that combines external fact-checking sources, traditional machine learning, and transformer-based NLP models.

Instead of relying solely on machine learning predictions, the system follows a layered decision pipeline:

1. Verify claims using Google's Fact Check API.
2. Match similar claims using Fuzzy Matching.
3. Use a TF-IDF + Logistic Regression classifier for fast prediction.
4. Route low-confidence predictions to a fine-tuned DistilBERT model for deeper contextual analysis.

The design philosophy is:

**Verified Knowledge > Machine Learning Prediction**

Whenever a verified fact-check exists, the system prioritizes trusted fact-checking sources over model-generated predictions.

---

## System Architecture

```text
User Input
    ↓
Text Preprocessing
    ↓
Google Fact Check API
    ↓
Fuzzy Matching
    ↓
TF-IDF + Logistic Regression
    ↓
Confidence Threshold
    ↓
Fine-Tuned DistilBERT
    ↓
Final Prediction
```

---

## Key Features

* Google Fact Check API integration
* Fuzzy claim matching using FuzzyWuzzy
* TF-IDF feature extraction
* Logistic Regression classification
* Confidence-based model routing
* Fine-tuned DistilBERT fallback classifier
* Fact-check logging system
* Retraining pipeline for model updates

---

## Machine Learning Pipeline

### Fact Verification Layer

The system first queries Google's Fact Check API to determine whether a submitted claim has already been verified by trusted fact-checking organizations.

When a verified match is found, the fact-check result is returned directly without performing machine learning inference.

### Traditional Machine Learning Layer

If no verified fact-check is available:

* Text is cleaned and normalized
* TF-IDF converts text into numerical vectors
* Logistic Regression generates predictions and confidence scores

### Confidence-Based Routing

The confidence score produced by Logistic Regression is used as a routing mechanism.

* High-confidence predictions are returned directly.
* Low-confidence predictions are routed to a fine-tuned DistilBERT model for further analysis.

### DistilBERT Layer

For uncertain claims, the system uses a fine-tuned DistilBERT classifier to perform contextual classification before generating the final prediction.

---

## Fact-Check Logging and Retraining

Verified fact-check results are stored in a JSONL log file.

The logged claims can be reused to create additional training data and support future model retraining.

The retraining pipeline:

* Loads logged claims
* Applies preprocessing
* Generates TF-IDF features
* Trains a Logistic Regression model
* Evaluates model performance
* Saves updated model artifacts

---

## Technologies Used

### Backend

* Flask
* Flask-CORS

### NLP & Machine Learning

* TF-IDF
* Logistic Regression
* DistilBERT
* Scikit-Learn
* PyTorch

### Fact Verification

* Google Fact Check API
* FuzzyWuzzy

### Data Processing

* Pandas
* JSON

### Model Persistence

* Joblib

---

## Project Structure

```text
backend/
├── app.py
├── prediction/
├── templates/
├── saved_models/

frontend/

models/

training/
├── logistic_regression_training.ipynb
├── distilbert_training.ipynb
```

---

## Key Design Principle

Rather than treating fake news detection as a pure classification problem, the system combines:

* Fact Verification
* Information Retrieval
* Traditional Machine Learning
* Transformer-Based NLP

into a single layered decision pipeline.

This allows verified external information to take priority whenever available while still leveraging machine learning and deep learning models when fact-check evidence is unavailable.

```
```
