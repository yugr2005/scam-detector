# looks inside our best model (Logistic Regression + tfidf words) to see
# WHY it flags real legit alerts as scams
# run from the main project folder: python src/error_analysis.py

import pandas as pd
import matplotlib.pyplot as plt

from evaluate_models import load_all, build_pipeline

FIG_DIR = "reports/figures"


if __name__ == "__main__":
    train, test, alerts = load_all()
    alerts_full = pd.read_csv("data/processed/legit_alerts.csv")   # has the category column
    alerts["category"] = alerts_full["category"]

    pipe = build_pipeline("B: tfidf words", "Logistic Regression")
    pipe.fit(train["clean_text"], train["label"])

    # get the two parts out of the pipeline
    vectorizer = pipe.named_steps["features"]
    model = pipe.named_steps["model"]

    # 1. one weight per word: positive = pushes to scam, negative = pushes to legit
    weights = pd.Series(model.coef_[0], index=vectorizer.get_feature_names_out()).sort_values()
    top_scam = weights.tail(15)[::-1]
    top_legit = weights.head(15)
    print("===== words that push most toward SCAM =====")
    print(top_scam.round(2).to_string())
    print("\n===== words that push most toward LEGIT =====")
    print(top_legit.round(2).to_string())

    # chart of both lists
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(top_scam.index[::-1], top_scam.values[::-1], color="#00b894")
    axes[0].set_title("Pushes toward SCAM")
    axes[1].barh(top_legit.index, top_legit.values, color="#257de0")
    axes[1].set_title("Pushes toward LEGIT")
    for ax in axes:
        ax.set_xlabel("Model weight (coefficient)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("What the best model learned (Logistic Regression + tfidf words)")
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/5_model_top_words.png", dpi=150)
    plt.close(fig)
    print("\nsaved 5_model_top_words.png")

    # 2. scam probability for every legit alert, and % flagged per category
    alerts["scam_prob"] = pipe.predict_proba(alerts["clean_text"])[:, 1]
    alerts["flagged"] = alerts["scam_prob"] >= 0.5
    per_cat = alerts.groupby("category")["flagged"].mean().sort_values(ascending=False)
    print("\n===== % of legit alerts flagged, by category =====")
    print((per_cat * 100).round(0).to_string())

    # 3. the few alerts it got RIGHT (lowest scam probability)
    print("\n===== alerts the model correctly left alone =====")
    for _, row in alerts.sort_values("scam_prob").head(3).iterrows():
        print(f"({row['scam_prob']:.2f}) {row['text']}")

    # 4. explain one flagged alert: which words pushed it toward scam
    example = alerts.iloc[0]
    x = vectorizer.transform([example["clean_text"]]).toarray()[0]
    pushes = pd.Series(x * model.coef_[0], index=vectorizer.get_feature_names_out())
    pushes = pushes[pushes != 0].sort_values(ascending=False)
    print(f"\n===== why this alert was flagged (scam prob {example['scam_prob']:.2f}) =====")
    print(example["text"])
    print("cleaned:", example["clean_text"])
    print(pushes.head(8).round(2).to_string())