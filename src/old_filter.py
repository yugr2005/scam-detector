# experiment 1: train a spam filter ONLY on 2012 data (like most old filters / class projects),
# then see how it does on 2012 test messages vs modern scams

import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from clean_data import mask_text

DB_PATH = "data/processed/scam_texts.db"

def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT clean_text, label, source, split FROM clean_messages", conn)
    alerts = pd.read_sql("SELECT text FROM legit_alerts", conn)
    conn.close()

    alerts["clean_text"] = alerts["text"].apply(mask_text)
    return df, alerts


def get_scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division = 0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

if __name__ == "__main__":
    df, alerts = load_data()

    old_train = df[(df["source"] == "uci_2012") & (df["split"] == "train")]
    old_test = df[(df["source"] == "uci_2012") & (df["split"] == "test")]
    modern_test = df[(df["source"] == "imc_2025") & (df["split"] == "test")]
    print(f"old train: {len(old_train)} messages, old test: {len(old_test)} messages")
    print(f"modern test scams: {len(modern_test)}, legit alerts: {len(alerts)}")

    # learning the vocabulary from TRAINING messages only 
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(old_train["clean_text"])
    X_test = vectorizer.transform(old_test["clean_text"])
    X_modern = vectorizer.transform(modern_test["clean_text"])
    X_alerts = vectorizer.transform(alerts["clean_text"])

    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Naive Bayes": MultinomialNB(),
        # class_weight="balanced": spam is only ~12% of the data, so giving it more weight
        "Logistic Regression": LogisticRegression(max_iter = 1000, class_weight = "balanced"),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, old_train["label"])

        # test 1: 2012 test messages (same era it was trained on)
        scores = get_scores(old_test["label"], model.predict(X_test))

        # test 2: modern scams -> every one is a scam, so % flagged = recall
        scores["modern_scams_caught"] = model.predict(X_modern).mean()

        # test 3: legit alerts -> every one is legit, so % flagged = false alarm rate
        scores["legit_alerts_flagged"] = model.predict(X_alerts).mean()

        scores["model"] = name
        results.append(scores)

    results = pd.DataFrame(results).set_index("model").round(3)
    print("\nold filter (trained on 2012 data only)")
    print(results.to_string())
    results.to_csv("reports/results_old_filter.csv")
    print("\nsaved reports/results_old_filter.csv")