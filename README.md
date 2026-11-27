# Sentiment Analysis for Depression in Social Media Posts

A text-classification project focused on identifying depression-related signals in social media text using classical NLP baselines and deep learning / transformer models.

> **Disclaimer:** This project was developed for academic coursework (2nd-year AIML Skill Lab) and experimentation. It is not intended for medical screening, diagnosis, or crisis intervention.

## Dataset Overview
- **Total Size:** 200,000 records
- **Train / Test Split:** 140,000 training samples / 60,000 test samples

## Approaches & Models
- **Classical Baselines:** TF-IDF feature extraction with `LogisticRegression` and `LinearSVC`, including inspection of top predictive n-grams/words.
- **Deep Learning / Transformers:** Sequence and transformer experimentation with `DistilBERT`.
