# Test Logistic Regression
test_text_lr = "COVID-19 vaccines are effective and save lives."
tfidf_features = vectorizer.transform([test_text_lr])
logreg_pred = logreg_model.predict(tfidf_features)[0]
logreg_confidence = max(logreg_model.predict_proba(tfidf_features)[0])
print("Logistic Regression Prediction:", "Fake" if logreg_pred == 1 else "Real")
print("Logistic Regression Confidence:", logreg_confidence)

# Test Google Fact CHeck API
test_text = "COVID-19 vaccines cause infertility."
fact_check_result = check_fact_with_google(test_text)
print("Fact Check API Result:", fact_check_result)

# Test DistilBERT
test_text_bert = "Breaking news: Scientists discover a new planet similar to Earth."
distilbert_prediction = predict_with_distilbert(test_text_bert)
print("DistilBERT Prediction:", "Fake" if distilbert_prediction == 1 else "Real")

# Test the full hybrid prediction
test_text_hybrid = "COVID-19 vaccines cause infertility."
hybrid_result = hybrid_prediction(test_text_hybrid)
print("Hybrid Model Prediction:", hybrid_result)
