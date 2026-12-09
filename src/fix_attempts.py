# our models flag ~97% of real legit alerts as scams (see evaluate_models.py)
# here we try different fixes and compare them all against "no fix"
# run from the main project folder: python src/fix_attempts.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from evaluate_models import load_all, build_pipeline

FIG_DIR = "reports/figures"
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

# the two best models from the comparison
MODELS = [("B: tfidf words", "Logistic Regression"), ("C: tfidf characters", "Logistic Regression")]


def score(name, model_label, pipe, test, alerts, change_text=None):
    # change_text: optional function applied to the text before predicting
    # (so a fix that changes training text also changes test text the same way)
    test_text = test["clean_text"] if change_text is None else change_text(test["clean_text"])
    alert_text = alerts["clean_text"] if change_text is None else change_text(alerts["clean_text"])

    pred = pipe.predict(test_text)
    legit_2012 = (test["label"] == 0).values
    modern = (test["source"] == "imc_2025").values
    return {
        "fix": name,
        "model": model_label,
        "legit_2012_flagged": pred[legit_2012].mean(),
        "modern_scams_caught": pred[modern].mean(),
        "legit_alerts_flagged": pipe.predict(alert_text).mean(),
    }


def remove_tokens(texts):
    # fix 1: delete our masking tokens so the model can't use "has a link / phone / number"
    texts = texts.str.replace(r"\b(?:URL|PHONE|NUM|EMAIL)\b", " ", regex=True)
    return texts.str.replace(r"\s+", " ", regex=True).str.strip()

def threshold_curve(label, pipe, test, alerts):
    # fix 2: instead of "scam if probability >= 0.5", try stricter cutoffs
    scam_prob_test = pipe.predict_proba(test["clean_text"])[:, 1]
    scam_prob_alerts = pipe.predict_proba(alerts["clean_text"])[:, 1]
    legit_2012 = (test["label"] == 0).values
    modern = (test["source"] == "imc_2025").values

    rows = []
    for t in THRESHOLDS:
        rows.append({
            "fix": f"2. threshold {t}",
            "model": label,
            "legit_2012_flagged": (scam_prob_test[legit_2012] >= t).mean(),
            "modern_scams_caught": (scam_prob_test[modern] >= t).mean(),
            "legit_alerts_flagged": (scam_prob_alerts >= t).mean(),
        })
    return rows

def add_alert_categories(feat, model_name, label, train, test, alerts, weight=1):
    # fix 3: put SOME legit alerts into training, test on alerts from OTHER categories
    # 2 rounds (train on half the categories, test on the other half, then swap),
    # so every alert is tested once, always by a model that never saw its category
    cats = sorted(alerts["category"].unique())
    halves = [cats[0::2], cats[1::2]]   # every other category -> two groups of 5

    alert_preds = []
    test_preds = []
    for i in range(2):
        train_cats, test_cats = halves[i], halves[1 - i]
        extra = alerts[alerts["category"].isin(train_cats)]
        held_out = alerts[alerts["category"].isin(test_cats)]

        # training data + the extra legit alerts (label 0)
        X = pd.concat([train["clean_text"], extra["clean_text"]])
        y = pd.concat([train["label"], pd.Series(0, index=extra.index)])

        # weight: each extra alert counts as `weight` normal messages (1 = normal)
        sample_weight = [1] * len(train) + [weight] * len(extra)
        pipe = build_pipeline(feat, model_name)
        pipe.fit(X, y, model__sample_weight=sample_weight)

        alert_preds.append(pipe.predict(held_out["clean_text"]))
        test_preds.append(pipe.predict(test["clean_text"]))

    legit_2012 = (test["label"] == 0).values
    modern = (test["source"] == "imc_2025").values
    test_pred = np.mean(test_preds, axis=0)   # average of the 2 rounds on the normal test set
    return {
        "fix": f"3. add other alert categories (weight {weight})",
        "model": label,
        "legit_2012_flagged": test_pred[legit_2012].mean(),
        "modern_scams_caught": test_pred[modern].mean(),
        "legit_alerts_flagged": np.concatenate(alert_preds).mean(),   # every alert, tested once
    }


def plot_tradeoff(curves):
    # one line per model: x = false alarms on legit alerts, y = modern scams caught
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"Logistic Regression + B": "#257de0", "Logistic Regression + C": "#f47230"}
    for label, rows in curves.items():
        x = [r["legit_alerts_flagged"] * 100 for r in rows]
        y = [r["modern_scams_caught"] * 100 for r in rows]
        ax.plot(x, y, marker="o", linewidth=2, color=colors[label], label=label)
        offset = (5, 6) if label.endswith("C") else (5, -12)   # C labels above, B labels below
        for t, xi, yi in zip(THRESHOLDS, x, y):
            if t in [0.5, 0.8, 0.9, 0.95, 0.99]:   # skip 0.6 / 0.7, they crowd the top right
                ax.annotate(str(t), (xi, yi), textcoords="offset points", xytext=offset, fontsize=8)

    ax.set_xlabel("Legit alerts wrongly flagged (%)")
    ax.set_ylabel("Modern scams caught (%)")
    ax.set_title("Threshold trade-off\n(stricter cutoff = fewer false alarms but more missed scams)", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/6_threshold_tradeoff.png", dpi=150)
    plt.close(fig)
    print("saved 6_threshold_tradeoff.png")


if __name__ == "__main__":
    train, test, alerts = load_all()
    alerts["category"] = pd.read_csv("data/processed/legit_alerts.csv")["category"]
    results = []
    curves = {}   # threshold rows per model, for the chart

    for feat, model_name in MODELS:
        label = f"{model_name} + {feat[0]}"

        # reference: no fix (same as evaluate_models.py)
        pipe = build_pipeline(feat, model_name)
        pipe.fit(train["clean_text"], train["label"])
        results.append(score("0. no fix", label, pipe, test, alerts))

        # fix 2: stricter thresholds on the same no-fix model
        curves[label] = threshold_curve(label, pipe, test, alerts)
        results.extend(curves[label][1:])   # skip 0.5, it's the same as "no fix"

        # fix 1: remove URL / PHONE / NUM / EMAIL tokens everywhere
        pipe = build_pipeline(feat, model_name)
        pipe.fit(remove_tokens(train["clean_text"]), train["label"])
        results.append(score("1. remove tokens", label, pipe, test, alerts, change_text=remove_tokens))

        # fix 3: add half the alert categories to training, test on the other half (and swap)
        # 3b: same, but give those extra alerts more weight
        for w in [1, 5, 10, 20, 50]:
            results.append(add_alert_categories(feat, model_name, label, train, test, alerts, weight=w))

        print(f"done: {label}")

    plot_tradeoff(curves)

    results = pd.DataFrame(results).round(3)
    print("\n===== fix attempts =====")
    print(results.to_string(index=False))
    results.to_csv("reports/results_fixes.csv", index=False)
    print("\nsaved reports/results_fixes.csv")