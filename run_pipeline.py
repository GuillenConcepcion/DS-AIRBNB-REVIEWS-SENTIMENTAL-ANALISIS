"""
run_pipeline.py
Runs the full Airbnb NYC 2019 Sentiment Analysis pipeline:
  Step 1 - Data preprocessing & VADER labeling  -> reviews_cleaned.csv
  Step 2 - TF-IDF ML training                  -> Models/*.pkl
  Step 3 - Unit tests

Usage:
    venv/Scripts/python.exe run_pipeline.py
"""
import warnings, re, pickle, sys
from pathlib import Path
warnings.filterwarnings("ignore")

print("\n" + "="*60)
print("  🏠 Airbnb NYC 2019 – Sentiment Analysis Pipeline")
print("="*60)

# ─────────────────────────────────────────────────────────────
print("\n[1/3] Importing libraries…")
import pandas as pd
import numpy as np
import nltk
from nltk.corpus   import stopwords
from nltk.stem     import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.model_selection    import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing      import LabelEncoder
from sklearn.metrics            import accuracy_score, f1_score, classification_report
from sklearn.linear_model       import LogisticRegression
from sklearn.ensemble           import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm                import LinearSVC
from sklearn.neighbors          import KNeighborsClassifier
print("    ✓ Libraries loaded")

# ─────────────────────────────────────────────────────────────
print("\n[2/3] Downloading NLTK data…")
for pkg in ["vader_lexicon", "stopwords", "wordnet", "punkt", "omw-1.4"]:
    nltk.download(pkg, quiet=True)
print("    ✓ NLTK data ready")

BASE    = Path(__file__).parent / "AirBnb reviews Sentimental Analysis"
DATASET = BASE / "Dataset"
CLEANED = DATASET / "Cleaned Data"
MODELS  = BASE / "Models"
IMAGES  = BASE / "Images"

for d in [CLEANED, MODELS, IMAGES]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 1 – Data Preprocessing & VADER Labeling")
print("="*60)

reviews_path = DATASET / "reviews.csv"
if not reviews_path.exists():
    print("  ✗ reviews.csv not found – running generate_data.py first…")
    import subprocess
    subprocess.run([sys.executable, str(DATASET / "generate_data.py")], check=True)

print("  Loading reviews…")
reviews  = pd.read_csv(reviews_path, parse_dates=["date"])
listings = pd.read_csv(DATASET / "AB_NYC_2019.csv")
print(f"    Reviews : {reviews.shape[0]:,} rows")
print(f"    Listings: {listings.shape[0]:,} rows")

# Merge
df = reviews.merge(
    listings[["id","neighbourhood_group","neighbourhood","room_type","price"]],
    left_on="listing_id", right_on="id", how="left"
).drop(columns="id_y", errors="ignore").rename(columns={"id_x":"review_id"})
df.dropna(subset=["comments"], inplace=True)
df["comments"] = df["comments"].astype(str)

print(f"  Merged : {df.shape[0]:,} rows")

# Text cleaning
STOP_WORDS  = set(stopwords.words("english"))
lemmatizer  = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", " ", text)
    tokens = [lemmatizer.lemmatize(t) for t in text.split()
              if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

print("  Cleaning text…")
df["cleaned_text"] = df["comments"].apply(clean_text)

# VADER sentiment
print("  Running VADER sentiment scoring…")
sia = SentimentIntensityAnalyzer()
df["compound_score"] = df["comments"].apply(
    lambda t: sia.polarity_scores(t)["compound"]
)
df["sentiment"] = df["compound_score"].apply(
    lambda s: "Positive" if s >= 0.05 else ("Negative" if s <= -0.05 else "Neutral")
)

dist = df["sentiment"].value_counts()
print(f"\n  Sentiment distribution:")
for label, count in dist.items():
    pct = count / len(df) * 100
    bar = "█" * int(pct / 2)
    print(f"    {label:<10} {count:>6,}  ({pct:.1f}%)  {bar}")

# Save
save_cols = ["review_id","listing_id","date","reviewer_name",
             "comments","cleaned_text","compound_score","sentiment",
             "neighbourhood_group","neighbourhood","room_type","price"]
out_path = CLEANED / "reviews_cleaned.csv"
df[save_cols].to_csv(out_path, index=False)
print(f"\n  ✅ Saved: {out_path}  ({len(df):,} rows)")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 2 – Machine Learning (TF-IDF + 6 Classifiers)")
print("="*60)

le      = LabelEncoder()
y_enc   = le.fit_transform(df["sentiment"])
X = df["cleaned_text"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)
print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

print("  Fitting TF-IDF vectorizer…")
tfidf = TfidfVectorizer(max_features=12_000, ngram_range=(1,2),
                        min_df=2, sublinear_tf=True)
X_train_v = tfidf.fit_transform(X_train)
X_test_v  = tfidf.transform(X_test)
print(f"  TF-IDF matrix: {X_train_v.shape}")

CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Linear SVM":          LinearSVC(max_iter=2000, C=1.0, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=50, random_state=42),
    "AdaBoost":            AdaBoostClassifier(n_estimators=50, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
}

results  = []
best_f1  = 0
best_clf = None
best_name = ""

for name, clf in CLASSIFIERS.items():
    print(f"  Training {name}…", end=" ", flush=True)
    clf.fit(X_train_v, y_train)
    y_pred = clf.predict(X_test_v)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")
    results.append({"Model": name, "Accuracy": acc, "F1": f1})
    print(f"Acc={acc:.4f}  F1={f1:.4f}")
    if f1 > best_f1:
        best_f1  = f1
        best_clf = clf
        best_name = name

# Sort & display
results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
print(f"\n  🏆 Best model: {best_name}  (F1={best_f1:.4f})")
print("\n  Classification report (best model):")
best_pred = best_clf.predict(X_test_v)
print(classification_report(y_test, best_pred, target_names=le.classes_, digits=3))

# Save models
model_map = {
    "tfidf_vectorizer.pkl":       tfidf,
    "label_encoder.pkl":          le,
    "best_model.pkl":             best_clf,
    "logistic_regression_model.pkl": CLASSIFIERS["Logistic Regression"],
    "c_support_vector_model.pkl":    CLASSIFIERS["Linear SVM"],
    "random_forest_model.pkl":       CLASSIFIERS["Random Forest"],
    "gradient_boosting_model.pkl":   CLASSIFIERS["Gradient Boosting"],
    "ada_boost_model.pkl":           CLASSIFIERS["AdaBoost"],
    "k_neighbors_model.pkl":         CLASSIFIERS["KNN"],
}
for fname, obj in model_map.items():
    with open(MODELS / fname, "wb") as f:
        pickle.dump(obj, f)

model_files = list(MODELS.glob("*.pkl"))
print(f"\n  ✅ Saved {len(model_files)} model files to Models/")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 3 – Running Unit Tests")
print("="*60)
import subprocess, sys as _sys
test_path = BASE / "test.py"
res = subprocess.run(
    [_sys.executable, "-m", "pytest", str(test_path), "-v", "--tb=short"],
    capture_output=False
)

# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  ✅ Pipeline Complete!")
print("="*60)
print("  Files ready:")
print(f"    Reviews cleaned : {CLEANED / 'reviews_cleaned.csv'}")
print(f"    Model files     : {len(model_files)} .pkl files in {MODELS}")
print()
print("  Next steps:")
print("    1. Launch dashboard:")
print(f"       cd '{BASE}'")
print("       streamlit run dashboard.py")
print()
print("    2. Open Jupyter for DL/LLM (select kernel: airbnb-venv):")
print("       - 3_deepLearning.ipynb")
print("       - 4_LLM.ipynb")
