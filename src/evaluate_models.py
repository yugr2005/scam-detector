# trains our shortlisted models on the FULL training set (once),
# then tests them on the test set (broken down by group) and on the legit alerts
# run from the main project folder: python src/evaluate_models.py

import sqlite3
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score

from clean_data import mask_text
from train_models import make_features, make_model

DB_PATH = "data/processed/scam_texts.db"

# (feature strategy, model) pairs we picked from the cross-validation results
SHORTLIST = [
    ("A: word counts", "Naive Bayes"),
    ("B: tfidf words", "Logistic Regression"),
    ("C: tfidf characters", "Logistic Regression"),
    ("A: word counts", "Decision Tree"),
    ("D: handmade (EDA)", "Logistic Regression"),
]


def load_all():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT clean_text, label, source, split FROM clean_messages", conn)
    alerts = pd.read_sql("SELECT text FROM legit_alerts", conn)
    conn.close()

    # legit alerts are raw text, clean them exactly like the training data
    alerts["clean_text"] = alerts["text"].apply(mask_text)
    return df[df["split"] == "train"], df[df["split"] == "test"], alerts


def build_pipeline(feat, model_name):
    return Pipeline([
        ("features", make_features(feat)),
        ("model", make_model(model_name)),
    ])


if __name__ == "__main__":
    train, test, alerts = load_all()
    print(f"train: {len(train)}, test: {len(test)}, legit alerts: {len(alerts)}")

    # the groups inside the test set (True/False masks)
    legit_2012 = (test["label"] == 0).values
    old_spam = ((test["source"] == "uci_2012") & (test["label"] == 1)).values
    modern = (test["source"] == "imc_2025").values

    results = []
    for feat, model_name in SHORTLIST:
        pipe = build_pipeline(feat, model_name)
        pipe.fit(train["clean_text"], train["label"])   # trained once, on all training data

        pred = pipe.predict(test["clean_text"])
        alert_pred = pipe.predict(alerts["clean_text"])

        results.append({
            "model": f"{model_name} + {feat[0]}",          # e.g. "Logistic Regression + B"
            "balanced_acc": balanced_accuracy_score(test["label"], pred),
            "legit_2012_flagged": pred[legit_2012].mean(),
            "modern_scams_caught": pred[modern].mean(),
            "old_spam_caught": pred[old_spam].mean(),
            "legit_alerts_flagged": alert_pred.mean(),
        })
        print(f"done: {model_name} + {feat}")

    results = pd.DataFrame(results).round(3)
    print("\n===== test set + legit alerts =====")
    print(results.to_string(index=False))
    results.to_csv("reports/results_test.csv", index=False)
    print("\nsaved reports/results_test.csv")