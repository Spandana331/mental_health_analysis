import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pickle

data = {
    "text": [
        "I feel so tired and nothing makes sense",
        "I can't sleep and I'm feeling nervous",
        "Everything is fine and I'm doing great",
        "I am worried about my future and exams",
        "I just want to cry and be alone",
        "I feel energetic and ready to go",
        "My heart is racing, I think I'm panicking",
        "Too many things to do, I feel pressure",
        "I feel okay, just an average day",
        "I’m feeling overwhelmed by responsibilities",
    ],
    "label": [
        "Depressed", "Anxious", "Happy", "Stressed", "Depressed",
        "Happy", "Anxious", "Stressed", "Neutral", "Stressed"
    ]
}

df = pd.DataFrame(data)
X = df['text']
y = df['label']

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model and vectorizer saved.")
