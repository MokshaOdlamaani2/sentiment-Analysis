# sentiment-Analysis


Sentiment Analysis Web App

A simple yet powerful sentiment analysis web application built using Flask, Scikit-learn, and TfidfVectorizer. The app predicts whether a given piece of text expresses a positive, negative, or neutral sentiment using a Logistic Regression model trained on the Sentiment140 dataset.

🔍 Features:

Classifies text as Positive, Negative, or Neutral

Built with a clean, modern HTML/CSS UI

Uses TF-IDF vectorization for feature extraction

Handles user input in real-time via Flask

Confidence-based logic for detecting neutral sentiment

Styled with gradient backgrounds and responsive layout

📦 Tech Stack:

Python

Flask

Scikit-learn

Pandas, NumPy

HTML, CSS (with custom styling)

Sentiment140 dataset

🚀 How it works:

The user enters text on the frontend.

The app vectorizes the input using a saved TF-IDF vectorizer.

A pre-trained Logistic Regression model predicts the sentiment.

If confidence is low, it returns neutral, else positive or negative.
