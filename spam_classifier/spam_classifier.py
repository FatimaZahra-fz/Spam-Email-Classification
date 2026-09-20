import pandas as pd
import numpy as np
import re
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

# ----------------------------
# 1. LOAD DATA
# ----------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")

df = df[['message', 'label']]
df.columns = ['label', 'text']

print("\nRaw labels found in dataset:")
print(df['label'].value_counts())

# ----------------------------
# 2. CLEAN LABELS (SAFE MODE)
# ----------------------------

df['label'] = df['label'].astype(str).str.lower().str.strip()

# Try mapping if possible
label_map = {}

unique_labels = df['label'].unique()

# Auto-detect labels safely
if 'spam' in unique_labels and 'ham' in unique_labels:
    label_map = {'spam': 1, 'ham': 0}
else:
    # fallback: treat most frequent as ham, least as spam
    counts = df['label'].value_counts()
    label_map = {
        counts.index[0]: 0,
        counts.index[1]: 1 if len(counts) > 1 else 0
    }

df['label_num'] = df['label'].map(label_map)

df = df.dropna(subset=['label_num'])
df['label_num'] = df['label_num'].astype(int)

print("\nAfter cleaning:")
print(df['label'].value_counts())

# ----------------------------
# 3. TEXT CLEANING
# ----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df['clean_text'] = df['text'].apply(clean_text)

# REMOVE EMPTY TEXTS
df = df[df['clean_text'].str.strip() != ""]

# ----------------------------
# 4. CHECK EMPTY DATA (CRITICAL FIX)
# ----------------------------
if len(df) == 0:
    raise ValueError("Dataset is empty after cleaning. Check your CSV file format!")

# ----------------------------
# 5. TF-IDF FEATURE EXTRACTION
# ----------------------------
tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(df['clean_text'])
y = df['label_num']

# ----------------------------
# 6. TRAIN TEST SPLIT
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 7. MODEL TRAINING
# ----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# ----------------------------
# 8. PREDICTION
# ----------------------------
y_pred = model.predict(X_test)

# ----------------------------
# 9. RESULTS
# ----------------------------
print("\n===================")
print("MODEL RESULTS")
print("===================")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))

# ----------------------------
# 10. TEST FUNCTION
# ----------------------------
def predict_email(text):
    text = clean_text(text)
    vector = tfidf.transform([text])
    pred = model.predict(vector)
    return "SPAM 🚨" if pred[0] == 1 else "NOT SPAM ✅"

print("\nTEST EXAMPLES:")
print(predict_email("Win a free iPhone now click here"))
print(predict_email("Are we meeting tomorrow?"))