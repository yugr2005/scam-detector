# research question 3: can disguised scams (cl1ck, upd@te) fool our models,
# and does our cleanup step (undo_disguise) fix it?
# run from the main project folder: python src/stress_tests.py

import sqlite3
import pandas as pd

from clean_data import mask_text
from make_disguised import undo_disguise
from evaluate_models import load_all, build_pipeline

DB_PATH = "data/processed/scam_texts.db"

# the 4 text-based models from our shortlist
MODELS = [
    ("A: word counts", "Naive Bayes"),
    ("B: tfidf words", "Logistic Regression"),
    ("C: tfidf characters", "Logistic Regression"),
    ("A: word counts", "Decision Tree"),
]


def load_disguised():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT text, disguised_text, cyrillic_partial, cyrillic_full FROM disguised_scams", conn)
    conn.close()
    return df


if __name__ == "__main__":
    train, test, alerts = load_all()
    disguised = load_disguised()
    print(f"disguised scams: {len(disguised)}")
    print("example:", disguised["disguised_text"].iloc[0][:100])
    print("after mask_text:", mask_text(disguised["disguised_text"].iloc[0])[:100])

    # every version of the same 500 scams, cleaned the way a real system would
    ATTACKS = {
        "original": disguised["text"],
        "digits": disguised["disguised_text"],
        "digits+cleanup": disguised["disguised_text"].apply(undo_disguise),
        "cyrillic_partial": disguised["cyrillic_partial"],
        "cyrillic_full": disguised["cyrillic_full"],
        "cyrillic_full+cleanup": disguised["cyrillic_full"].apply(undo_disguise),
    }
    ATTACKS = {name: texts.apply(mask_text) for name, texts in ATTACKS.items()}

    results = []
    for feat, model_name in MODELS:
        pipe = build_pipeline(feat, model_name)
        pipe.fit(train["clean_text"], train["label"])
        row = {"model": f"{model_name} + {feat[0]}"}
        for name, texts in ATTACKS.items():
            row[name] = pipe.predict(texts).mean()   # % of the 500 scams caught
        results.append(row)
        print(f"done: {model_name} + {feat}")

    results = pd.DataFrame(results).round(3)
    print("\n===== disguise attack (500 test scams) =====")
    print(results.to_string(index=False))
    results.to_csv("reports/results_disguise.csv", index=False)
    print("\nsaved reports/results_disguise.csv")