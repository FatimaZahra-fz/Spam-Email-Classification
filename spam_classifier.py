"""Training and prediction helpers for the email spam classifier."""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset" / "spam.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


def read_dataset():
    """Load and validate the project's labeled email dataset."""
    data = pd.read_csv(DATASET_PATH)
    if not {"label", "message"}.issubset(data.columns):
        raise ValueError("dataset/spam.csv must contain label and message columns.")
    data = data.dropna(subset=["label", "message"]).copy()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["label"].isin(["spam", "ham"]) & data["message"].ne("")]
    if data["label"].nunique() != 2:
        raise ValueError("The dataset must include both spam and ham examples.")
    return data


def train_and_save():
    """Evaluate the model, then fit it on all available data and save artifacts."""
    data = read_dataset()
    test_count = max(2, round(len(data) * 0.25))
    if test_count >= len(data):
        raise ValueError("Add more labeled examples before training the model.")

    train_text, test_text, train_labels, test_labels = train_test_split(
        data["message"],
        data["label"],
        test_size=test_count,
        random_state=42,
        stratify=data["label"],
    )
    evaluation_vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=1
    )
    evaluation_train = evaluation_vectorizer.fit_transform(train_text)
    evaluation_model = MultinomialNB()
    evaluation_model.fit(evaluation_train, train_labels)
    predictions = evaluation_model.predict(
        evaluation_vectorizer.transform(test_text)
    )

    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=1
    )
    features = vectorizer.fit_transform(data["message"])
    model = MultinomialNB()
    model.fit(features, data["label"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    with VECTORIZER_PATH.open("wb") as file:
        pickle.dump(vectorizer, file)

    matrix = confusion_matrix(test_labels, predictions, labels=["ham", "spam"])
    metrics = {
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "report": classification_report(
            test_labels, predictions, labels=["ham", "spam"], output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": matrix.tolist(),
        "test_count": len(test_labels),
        "dataset_count": len(data),
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class SpamClassifier:
    """Load the saved model and classify email text."""

    def __init__(self):
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            train_and_save()
        with MODEL_PATH.open("rb") as file:
            self.model = pickle.load(file)
        with VECTORIZER_PATH.open("rb") as file:
            self.vectorizer = pickle.load(file)

    def predict(self, message):
        message = str(message).strip()
        if not message:
            raise ValueError("Enter an email message to analyze.")
        features = self.vectorizer.transform([message])
        label = str(self.model.predict(features)[0])
        probabilities = self.model.predict_proba(features)[0]
        spam_index = list(self.model.classes_).index("spam")
        return {
            "label": label,
            "confidence": float(probabilities.max()),
            "spam_probability": float(probabilities[spam_index]),
        }
