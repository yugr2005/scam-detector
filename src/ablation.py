# ablation: what does our masking step (clean_data.py) actually do?
# train the same model on RAW text vs MASKED text and compare.
# if the raw model only works because of the researchers' <TAGS>, it's cheating

import sqlite3
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from clean_data import mask_text
from evaluate_models import build_pipeline

DB_PATH = "data/processed/scam_texts.db"

def remove_imc_tags(texts):
    # real scams on a phone don't have the researchers' privacy tags like <DATE_TIME>
    return texts.str.replace(r"<[A-Z_]+>", " ", regex=True)

def prepare(texts, masked):
    # masked=True -> our normal cleaning, masked=False -> leave the raw text alone
    if masked:
        return texts.apply(mask_text)
    return texts

if __name__ == "__main__":

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT text, clean_text, label, source, split FROM clean_messages", conn)
    alerts = pd.read_sql("SELECT text FROM legit_alerts", conn)
    conn.close()

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    modern = test[test["source"] == "imc_2025"]
    legit_2012 = test[test["label"] == 0]

    has_tag = modern["text"].str.contains(r"<[A-Z_]+>", regex = True).mean()
    print(f"modern test scams with at least one IMC tag: {has_tag:.0%}")

    folds = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
    results = []
    for name, masked in [("raw (no masking)", False), ("masked (ours)", True)]:
        X_train = prepare(train["text"], masked)
        cv = cross_val_score(build_pipeline("B: tfidf words", "Logistic Regression"), X_train, train["label"], cv = folds, scoring = "balanced_accuracy")

        pipe = build_pipeline("B: tfidf words", "Logistic Regression")
        pipe.fit(X_train, train["label"])

        results.append({
            "version": name,
            "cv_balanced_acc": cv.mean(),
            "modern_caught": pipe.predict(prepare(modern["text"], masked)).mean(),
            "modern_caught_no_tags": pipe.predict(prepare(remove_imc_tags(modern["text"]), masked)).mean(),
            "legit_2012_flagged": pipe.predict(prepare(legit_2012["text"], masked)).mean(),
            "legit_alerts_flagged": pipe.predict(prepare(alerts["text"], masked)).mean(),
        })

        weights = pd.Series(pipe.named_steps["model"].coef_[0], index = pipe.named_steps["features"].get_feature_names_out())
        print(f"\ntop scam words, {name}: {list(weights.sort_values().tail(8)[::-1].index)}")

    results = pd.DataFrame(results).round(3)
    print("\n ablation: masking on vs off (Logistic Regression + B) ")
    print(results.to_string(index = False))
    results.to_csv("reports/results_ablation.csv", index = False)
    print("\nsaved reports/results_ablation.csv")