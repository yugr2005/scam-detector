# our models flag ~97% of real legit alerts as scams 
# here we  are trying 3 fixes and compare them against "no fix":
#   1. remove the URL / PHONE / NUM / EMAIL tokens
#   2. use a stricter cutoff on the scam probability (threshold)
#   3. add some real legit alerts to the training data

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from evaluate_models import load_all, build_pipeline

FIG_DIR = "reports/figures"
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]   # 0.5 is the normal cutoff
WEIGHTS = [1, 5, 10, 20, 50]                          # for fix 3

# the two best models from the comparison
MODELS = [("B: tfidf words", "Logistic Regression"), ("C: tfidf characters", "Logistic Regression")]


def make_row(fix, label, test, test_pred, alert_pred):
    # turns predictions (1 = flagged as scam) into one row of our results table
    legit_2012 = (test["label"] == 0).values
    modern = (test["source"] == "imc_2025").values
    return {
        "fix": fix,
        "model": label,
        "legit_2012_flagged": test_pred[legit_2012].mean(),
        "modern_scams_caught": test_pred[modern].mean(),
        "legit_alerts_flagged": alert_pred.mean(),
    }


def remove_tokens(texts):
    # fix 1: delete our masking tokens so the model can not use "has a link / phone / number"
    texts = texts.str.replace(r"\b(?:URL|PHONE|NUM|EMAIL)\b", " ", regex=True)
    return texts.str.replace(r"\s+", " ", regex=True).str.strip()


def add_alert_categories(feat, model_name, label, train, test, alerts, weight):
    # fix 3: put SOME legit alerts into training, test on alerts from OTHER categories
    # 2 rounds (train on half the categories, test on the other half, then swap), so every alert is tested once, always by a model that never saw its category
    cats = sorted(alerts["category"].unique())
    halves = [cats[0::2], cats[1::2]]   # every other category -> two groups of 5

    alert_preds = []
    test_preds = []
    for i in range(2):
        extra = alerts[alerts["category"].isin(halves[i])]
        held_out = alerts[alerts["category"].isin(halves[1 - i])]

        X = pd.concat([train["clean_text"], extra["clean_text"]])
        y = pd.concat([train["label"], pd.Series(0, index=extra.index)])

        # weight: each extra alert counts as `weight` normal messages (1 = normal)
        sample_weight = [1] * len(train) + [weight] * len(extra)
        pipe = build_pipeline(feat, model_name)
        pipe.fit(X, y, model__sample_weight=sample_weight)

        alert_preds.append(pipe.predict(held_out["clean_text"]))
        test_preds.append(pipe.predict(test["clean_text"]))

    test_pred = np.mean(test_preds, axis=0)  
    return make_row(f"3. add other alert categories (weight {weight})", label, test,
                    test_pred, np.concatenate(alert_preds))

def plot_tradeoff(curves):
    # one line per model: x = false alarms on legit alerts, y = modern scams caught
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = {"Logistic Regression + B": "#257de0", "Logistic Regression + C": "#f47230"}
    for label, rows in curves.items():
        x = [r["legit_alerts_flagged"] * 100 for r in rows]
        y = [r["modern_scams_caught"] * 100 for r in rows]
        ax.plot(x, y, marker="o", linewidth=2, color=colors[label], label=label)
        offset = (5, 6) if label.endswith("C") else (5, -12) 
        for t, xi, yi in zip(THRESHOLDS, x, y):
            if t not in [0.6, 0.7]:   
                ax.annotate(str(t), (xi, yi), textcoords="offset points", xytext=offset, fontsize=9)

    ax.set_xlabel("Legit alerts wrongly flagged (%)")
    ax.set_ylabel("Modern scams caught (%)")
    ax.set_title("Threshold trade-off\n(stricter cutoff = fewer false alarms but more missed scams)",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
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
    curves = {}  

    for feat, model_name in MODELS:
        label = f"{model_name} + {feat[0]}"

        pipe = build_pipeline(feat, model_name)
        pipe.fit(train["clean_text"], train["label"])
        test_prob = pipe.predict_proba(test["clean_text"])[:, 1]
        alert_prob = pipe.predict_proba(alerts["clean_text"])[:, 1]

        # "no fix" (cutoff 0.5) + fix 2: stricter cutoffs on the same model
        curves[label] = []
        for t in THRESHOLDS:
            fix = "0. no fix" if t == 0.5 else f"2. threshold {t}"
            curves[label].append(make_row(fix, label, test, test_prob >= t, alert_prob >= t))
        results.extend(curves[label])

        # fix 1: remove URL / PHONE / NUM / EMAIL tokens everywhere (train AND test)
        pipe = build_pipeline(feat, model_name)
        pipe.fit(remove_tokens(train["clean_text"]), train["label"])
        results.append(make_row("1. remove tokens", label, test,
                                pipe.predict(remove_tokens(test["clean_text"])),
                                pipe.predict(remove_tokens(alerts["clean_text"]))))

        # fix 3: add alert categories to training, with more and more weight
        for w in WEIGHTS:
            results.append(add_alert_categories(feat, model_name, label, train, test, alerts, w))

        print(f"done: {label}")

    plot_tradeoff(curves)

    results = pd.DataFrame(results).round(3)
    print("\n fix attempts: ")
    print(results.to_string(index=False))
    results.to_csv("reports/results_fixes.csv", index=False)
    print("\nsaved reports/results_fixes.csv")