
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# App title
st.title("🎬 Movie Review Sentiment Analyzer")

st.write(
    "Enter a movie review below to find out "
    "whether its sentiment is Positive or Negative."
)

# User input
review = st.text_area("Enter your movie review:")

# Analyze button
if st.button("Analyze Sentiment"):

    if review.strip():

        review_vectorized = vectorizer.transform([review])

        prediction = model.predict(review_vectorized)[0]
        probabilities = model.predict_proba(review_vectorized)[0]

        confidence = max(probabilities) * 100

        if prediction == "pos":
            st.success("Sentiment: Positive 😊")
        else:
            st.error("Sentiment: Negative 😞")

        st.write(f"Prediction confidence: {confidence:.2f}%")

    else:
        st.warning("Please enter a review first.")

st.divider()

st.caption(
    "Built using Python, Scikit-learn, TF-IDF and Logistic Regression."
)
