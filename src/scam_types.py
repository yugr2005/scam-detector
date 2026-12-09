# research question 4: can we tell WHAT KIND of scam a message is?
# multi-class: banking / government / delivery / telecom (the 4 clear types from EDA chart 1)
# run from the main project folder: python src/scam_types.py

import sqlite3
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from train_models import make_features, make_model

DB_PATH = "data/processed/scam_texts.db"
TYPES = ["banking", "government", "delivery", "telecom"]
FIG_DIR = "reports/figures"


def load_types():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT clean_text, scam_type, split FROM clean_messages WHERE source = 'imc_2025'", conn)
    conn.close()
    df = df[df["scam_type"].isin(TYPES)]   # drops others / spam / wrong number / hey mum/dad / the 1 empty one
    return df[df["split"] == "train"], df[df["split"] == "test"]

def plot_confusion(y_true, y_pred):
    # rows = true type, columns = predicted type, each row shown as % (adds up to 100)
    matrix = confusion_matrix(y_true, y_pred, labels=TYPES)
    percent = matrix / matrix.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)

    # write the % and the count in each cell (white text on dark cells so it stays readable)
    for i in range(len(TYPES)):
        for j in range(len(TYPES)):
            color = "white" if percent[i, j] > 60 else "black"
            ax.text(j, i, f"{percent[i, j]:.0f}%\n({matrix[i, j]})", ha="center", va="center",
                    color=color, fontsize=9)

    ax.set_xticks(range(len(TYPES)))
    ax.set_xticklabels(TYPES)
    ax.set_yticks(range(len(TYPES)))
    ax.set_yticklabels(TYPES)
    ax.set_xlabel("Predicted type")
    ax.set_ylabel("True type")
    ax.set_title("Scam type confusion matrix (test set, % of each true type)")
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/7_scam_type_confusion.png", dpi=150)
    plt.close(fig)
    print("saved 7_scam_type_confusion.png")


if __name__ == "__main__":
    train, test = load_types()
    print("training messages per type:")
    print(train["scam_type"].value_counts().to_string())

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for feat in ["B: tfidf words", "C: tfidf characters"]:
        for model_name in ["Majority baseline", "Naive Bayes", "Logistic Regression", "Decision Tree"]:
            pipe = Pipeline([("features", make_features(feat)), ("model", make_model(model_name))])
            scores = cross_validate(
                pipe, train["clean_text"], train["scam_type"], cv=folds,
                scoring=["accuracy", "balanced_accuracy", "f1_macro"],
            )
            results.append({
                "features": feat,
                "model": model_name,
                "accuracy": scores["test_accuracy"].mean(),
                "balanced_acc": scores["test_balanced_accuracy"].mean(),
                "macro_f1": scores["test_f1_macro"].mean(),
            })
            print(f"done: {feat:22} | {model_name:20} | macro f1 = {results[-1]['macro_f1']:.3f}")

    results = pd.DataFrame(results).round(3)
    print("\n===== scam type classifier: 5-fold CV =====")
    print(results.to_string(index=False))
    results.to_csv("reports/results_scam_types_cv.csv", index=False)
    print("\nsaved reports/results_scam_types_cv.csv")

    # final model: the CV winner, trained once on all training data, tested once
    best = Pipeline([("features", make_features("C: tfidf characters")),
                     ("model", make_model("Logistic Regression"))])
    best.fit(train["clean_text"], train["scam_type"])
    pred = best.predict(test["clean_text"])

    print("\n===== test set: Logistic Regression + C =====")
    print(classification_report(test["scam_type"], pred, labels=TYPES, digits=3))
    report = classification_report(test["scam_type"], pred, labels=TYPES, output_dict=True)
    pd.DataFrame(report).T.round(3).to_csv("reports/results_scam_types_test.csv")

    plot_confusion(test["scam_type"], pred)

    # a few mistakes, to see why it got confused
    mistakes = test[test["scam_type"] != pred].copy()
    mistakes["predicted"] = pred[test["scam_type"].values != pred]
    print(f"\n===== {len(mistakes)} mistakes, 5 examples =====")
    for _, row in mistakes.sample(5, random_state=1).iterrows():
        print(f"[true: {row['scam_type']} | predicted: {row['predicted']}] {row['clean_text'][:110]}")