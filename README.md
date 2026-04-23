# 🎬 IMDB Sentiment Analysis - Deep Learning Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

## 📋 Project Overview

This project implements **Deep Learning models** for sentiment analysis on IMDB movie reviews. Two different architectures are trained and compared:

- **ANN (Artificial Neural Network)** with TF-IDF features
- **BiLSTM (Bidirectional LSTM)** with word embeddings

## 🚀 Features

- ✅ Real-time sentiment prediction (Positive/Negative)
- ✅ Comparison between ANN and BiLSTM models
- ✅ Beautiful dark-themed web interface
- ✅ Preprocessing: Stopwords removal, Lemmatization, Tokenization
- ✅ Confidence scores for each prediction

## 📊 Model Performance

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| BiLSTM (Adam) | ~89% | 0.885 |
| ANN (Adam) | ~87% | 0.864 |

## 🛠️ Technologies Used

- **TensorFlow / Keras** - Deep Learning models
- **Streamlit** - Web interface
- **NLTK** - Text preprocessing
- **Scikit-learn** - TF-IDF vectorization
- **Matplotlib / Seaborn** - Visualizations

## 📁 Project Structure
