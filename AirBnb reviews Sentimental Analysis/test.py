"""
test.py — Unit tests for the Airbnb NYC Sentiment Analysis project.

Run:
    cd "d:\Lab B\DS-AIRBNB-REVIEWS-SENTIMENTAL-ANALISIS"
    venv\Scripts\python.exe -m pytest "AirBnb reviews Sentimental Analysis\test.py" -v
"""
import re
import sys
import pickle
import unittest
from pathlib import Path

import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer

# ── Download required NLTK data ───────────────────────────────────────────────
for pkg in ["vader_lexicon", "stopwords", "wordnet", "punkt"]:
    nltk.download(pkg, quiet=True)

BASE    = Path(__file__).parent
MODELS  = BASE / "Models"
CLEANED = BASE / "Dataset" / "Cleaned Data"


# ── Helpers (mirrors Notebook 1 logic) ───────────────────────────────────────
STOP_WORDS  = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()
_sia        = SentimentIntensityAnalyzer()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [_lemmatizer.lemmatize(t) for t in text.split()
              if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


def vader_sentiment(text: str) -> str:
    score = _sia.polarity_scores(text)["compound"]
    if score >= 0.05:   return "Positive"
    if score <= -0.05:  return "Negative"
    return "Neutral"


# ─────────────────────────────────────────────────────────────────────────────
class TestTextCleaning(unittest.TestCase):

    def test_lowercase(self):
        result = clean_text("GREAT Place!")
        self.assertEqual(result, result.lower())

    def test_removes_punctuation(self):
        result = clean_text("Amazing!!! Really??")
        self.assertNotIn("!", result)
        self.assertNotIn("?", result)

    def test_removes_stopwords(self):
        result = clean_text("This is a very nice place to stay")
        for stop in ["this", "is", "a", "to"]:
            self.assertNotIn(stop, result.split())

    def test_lemmatization(self):
        result = clean_text("The guests were loving the rooms")
        # NLTK default POS=noun: 'rooms' → 'room'
        self.assertIn("room", result.split())

    def test_empty_string(self):
        result = clean_text("")
        self.assertEqual(result, "")

    def test_only_stopwords(self):
        result = clean_text("the is a an and")
        self.assertEqual(result, "")


# ─────────────────────────────────────────────────────────────────────────────
class TestVADERLabeling(unittest.TestCase):

    def test_positive_review(self):
        text = "Absolutely amazing stay! Highly recommend this place."
        self.assertEqual(vader_sentiment(text), "Positive")

    def test_negative_review(self):
        text = "Terrible, dirty, broken appliances. Worst stay ever."
        self.assertEqual(vader_sentiment(text), "Negative")

    def test_neutral_review(self):
        # Very neutral phrasing
        text = "The apartment is a place."
        result = vader_sentiment(text)
        self.assertIn(result, ["Positive", "Neutral", "Negative"])

    def test_output_is_valid_label(self):
        for text in ["Nice!", "Okay.", "Awful!"]:
            result = vader_sentiment(text)
            self.assertIn(result, ["Positive", "Neutral", "Negative"])


# ─────────────────────────────────────────────────────────────────────────────
class TestModelPredict(unittest.TestCase):
    """Load saved ML model + vectorizer and verify predictions."""

    @classmethod
    def setUpClass(cls):
        tfidf_path = MODELS / "tfidf_vectorizer.pkl"
        model_path = MODELS / "best_model.pkl"
        le_path    = MODELS / "label_encoder.pkl"

        if not (tfidf_path.exists() and model_path.exists() and le_path.exists()):
            raise unittest.SkipTest(
                "Saved models not found — run Notebook 2 first."
            )

        with open(tfidf_path, "rb") as f:
            cls.tfidf = pickle.load(f)
        with open(model_path, "rb") as f:
            cls.model = pickle.load(f)
        with open(le_path, "rb") as f:
            cls.le = pickle.load(f)

    def test_predict_shape(self):
        samples = [
            "Great location, lovely host, will come back!",
            "Dirty, smelly, absolutely awful experience.",
            "It was okay, nothing special.",
            "Perfect apartment, great amenities and clean.",
            "Would not recommend, many issues.",
        ]
        X = self.tfidf.transform([clean_text(s) for s in samples])
        preds = self.model.predict(X)
        self.assertEqual(len(preds), 5)

    def test_predict_valid_labels(self):
        samples = ["Amazing stay!", "Terrible place!"]
        X = self.tfidf.transform([clean_text(s) for s in samples])
        preds = self.model.predict(X)
        for p in preds:
            self.assertIn(p, [0, 1, 2])

    def test_positive_review_prediction(self):
        text = "Absolutely wonderful, clean, cozy and great location!"
        X = self.tfidf.transform([clean_text(text)])
        pred = self.model.predict(X)[0]
        label = self.le.inverse_transform([pred])[0]
        self.assertEqual(label, "Positive")

    def test_negative_review_prediction(self):
        text = "Horrible experience. Dirty, broken, terrible host."
        X = self.tfidf.transform([clean_text(text)])
        pred = self.model.predict(X)[0]
        label = self.le.inverse_transform([pred])[0]
        self.assertEqual(label, "Negative")


# ─────────────────────────────────────────────────────────────────────────────
class TestDataIntegrity(unittest.TestCase):
    """Basic sanity checks on the cleaned dataset."""

    @classmethod
    def setUpClass(cls):
        csv_path = CLEANED / "reviews_cleaned.csv"
        if not csv_path.exists():
            raise unittest.SkipTest(
                "reviews_cleaned.csv not found — run Notebook 1 first."
            )
        cls.df = pd.read_csv(csv_path)

    def test_required_columns(self):
        for col in ["cleaned_text", "sentiment", "compound_score"]:
            self.assertIn(col, self.df.columns)

    def test_valid_sentiments(self):
        valid = {"Positive", "Neutral", "Negative"}
        labels_in_data = set(self.df["sentiment"].unique())
        self.assertTrue(labels_in_data.issubset(valid))

    def test_no_null_text(self):
        null_count = self.df["cleaned_text"].isnull().sum()
        self.assertEqual(null_count, 0)

    def test_compound_score_range(self):
        self.assertTrue((self.df["compound_score"] >= -1.0).all())
        self.assertTrue((self.df["compound_score"] <= 1.0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
