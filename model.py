import pandas as pd
import numpy as np

# NLP
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords')
nltk.download('wordnet')

df = pd.read_csv(r"D:\AI SENTIMENT ANALYSIS\chatgpt_style_reviews_dataset.csv")

df.head()
df.info()

def label_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["sentiment"] = df["rating"].apply(label_sentiment)

df["sentiment"].value_counts()

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]
    return " ".join(words)

df["clean_review"] = df["review"].apply(clean_text)

sns.countplot(x="sentiment", data=df)
plt.title("Sentiment Distribution")
plt.show()

sns.countplot(x="rating", data=df)
plt.title("Rating Distribution")
plt.show()

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])
rating_trend = df.groupby(df["date"].dt.to_period("M"))["rating"].mean()

rating_trend.plot(kind="line", figsize=(10,5))
plt.title("Average Rating Over Time")
plt.ylabel("Average Rating")
plt.show()

X = df["clean_review"]
y = df["sentiment"]

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1,2)
)

X_tfidf = tfidf.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)

print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))


lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))


cm = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=lr_model.classes_,
            yticklabels=lr_model.classes_)

plt.title("Confusion Matrix - Logistic Regression")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.show()

y_prob = lr_model.predict_proba(X_test)

roc_auc = roc_auc_score(
    pd.get_dummies(y_test),
    y_prob,
    multi_class="ovr"
)

print("ROC-AUC Score:", roc_auc)

feature_names = np.array(tfidf.get_feature_names_out())

for i, label in enumerate(lr_model.classes_):
    top_words = feature_names[np.argsort(lr_model.coef_[i])[-10:]]
    print(f"\nTop words for {label}:")
    print(top_words)

import joblib

joblib.dump(lr_model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
