# Sentiment Analysis Using Machine Learning

## About the Project
This project is a Machine Learning-based Sentiment Analysis application that classifies movie reviews as Positive or Negative.

It uses Natural Language Processing (NLP) techniques to convert text into numerical features and Logistic Regression to predict sentiment.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- NLTK
- TF-IDF Vectorization
- Logistic Regression
- Streamlit

## Dataset
- NLTK Movie Reviews Dataset
- 2,000 movie reviews
- 1,000 Positive reviews
- 1,000 Negative reviews

## Model Performance
- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF
- Test Accuracy: 83%
- Train-Test Split: 80:20

## Project Structure
- `app.py` – Streamlit web application
- `sentiment_model.pkl` – Trained machine learning model
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer
- `requirements.txt` – Project dependencies

## How to Run Locally

1. Clone this repository:
   `git clone https://github.com/mgkrupa06/sentiment-analysis-ml.git`

2. Open the project folder.

3. Install dependencies:
   `pip install -r requirements.txt`

4. Run the application:
   `streamlit run app.py`

## Limitations
The model is trained on movie reviews. Its performance may differ when used with other types of text.

## Author
M G Krupa
