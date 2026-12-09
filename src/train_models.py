# experiment 2: train modern detectors on the combined training data
# (2012 legit + 2012 spam + modern scams) and compare
# 3 algorithms x several feature strategies using 5-fold cross-validation
# run from the main project folder: python src/train_models.py

import sqlite3
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

DB_PATH = "data/processed/scam_texts.db"

# patterns from our EDA (chart 3), searched in lowercase clean_text
PATTERNS = {
    "has_link": r"\burl\b",
    "has_phone": r"\bphone\b",
    "has_email": r"\bemail\b",
    "has_number": r"\bnum\b",
    "money": r"[$£€₹]|\b(?:rs|inr|usd|cash)\b",
    "prize_words": r"\b(?:win|won|winner|prize|free|claim|reward|congratulations)\b",
    "account_words": r"\b(?:account|verify|update|login|password|kyc|bank|card)\b",
    "urgency_words": r"\b(?:urgent|immediately|expire[sd]?|suspended|blocked|locked)\b",
}


def handmade_features(texts):
    # turns each message into 11 numbers based on what we found in the EDA
    texts = pd.Series(texts)
    lower = texts.str.lower()
    out = pd.DataFrame()

    for name, pattern in PATTERNS.items():
        out[name] = lower.str.contains(pattern, regex=True).astype(int)   # 1 = yes, 0 = no

    out["n_words"] = texts.str.split().str.len()
    letters = texts.str.count(r"[A-Za-z]").clip(lower=1)    # clip so we never divide by 0
    out["caps_ratio"] = texts.str.count(r"[A-Z]") / letters
    out["exclamations"] = texts.str.count("!")
    return out.values


def load_train():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT clean_text, label FROM clean_messages WHERE split = 'train'", conn)
    conn.close()
    return df


# ways to turn text into numbers (we make a NEW one each time, so nothing is shared between runs)
def make_features(name):
    if name == "A: word counts":
        return CountVectorizer(min_df=2)
    if name == "B: tfidf words":
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    if name == "C: tfidf characters":
        # pieces of 3-5 characters inside each word, keep the 50k most common
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50000)

    if name == "D: handmade (EDA)":
    # our 11 numbers, then scale them all to 0-1
        return Pipeline([
            ("handmade", FunctionTransformer(handmade_features)),
            ("scale", MinMaxScaler()),
        ])
    if name == "E: tfidf words + handmade":
        # B and D side by side (their columns glued together)
        return FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("handmade", make_features("D: handmade (EDA)")),
        ])


def make_model(name):
    if name == "Majority baseline":
        return DummyClassifier(strategy="most_frequent")
    if name == "Naive Bayes":
        return MultinomialNB()
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "Decision Tree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=42)


FEATURES = ["A: word counts", "B: tfidf words", "C: tfidf characters",
            "D: handmade (EDA)", "E: tfidf words + handmade"]
MODELS = ["Majority baseline", "Naive Bayes", "Logistic Regression", "Decision Tree"]


if __name__ == "__main__":
    train = load_train()
    print(f"training messages: {len(train)} ({train['label'].mean():.0%} scam)\n")

    # 5 folds, each keeps the same scam/legit ratio; shuffle with a fixed seed
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    for feat in FEATURES:
        for model_name in MODELS:
            # pipeline = vectorizer + model, so in every fold the vectorizer only
            # learns from that fold's training part (no leakage)
            pipe = Pipeline([
                ("features", make_features(feat)),
                ("model", make_model(model_name)),
            ])
            scores = cross_validate(
                pipe, train["clean_text"], train["label"],
                cv=folds, scoring=["accuracy", "balanced_accuracy", "precision", "recall", "f1"],
            )
            row = {
                "features": feat,
                "model": model_name,
                "accuracy": scores["test_accuracy"].mean(),
                "balanced_acc": scores["test_balanced_accuracy"].mean(),
                "balanced_acc_std": scores["test_balanced_accuracy"].std(),   # how much it varied between folds
                "precision": scores["test_precision"].mean(),
                "recall": scores["test_recall"].mean(),
                "f1": scores["test_f1"].mean(),
                "f1_std": scores["test_f1"].std(),   # how much f1 changed between folds
            }
            results.append(row)
            print(f"done: {feat:26} | {model_name:20} | f1 = {row['f1']:.3f} | balanced acc = {row['balanced_acc']:.3f}")

    results = pd.DataFrame(results).round(3)
    print("\n===== 5-fold cross-validation on the training set =====")
    print(results.to_string(index=False))
    results.to_csv("reports/results_cv.csv", index=False)
    print("\nsaved reports/results_cv.csv")