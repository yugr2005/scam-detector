# exploratory data analysis on the TRAINING set only (test set stays unseen)
# prints summary stats and saves charts to reports/figures/
# run from the main project folder: python src/eda.py

import re
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from scipy.stats import chi2_contingency, mannwhitneyu

DB_PATH = "data/processed/scam_texts.db"
FIG_DIR = "reports/figures"

# same order + same color for each group in every chart
GROUPS = ["Legit (2012)", "Old spam (2012)", "Modern scams (2017-23)"]
COLORS = {
    "Legit (2012)": "#257de0",            # blue
    "Old spam (2012)": "#f47230",         # orange
    "Modern scams (2017-23)": "#00b894",  # green
}

# simple yes/no checks for what a message contains
# (searched in lowercase clean_text, where links are already "url" and phones "phone")
FEATURES = {
    "Has a link": r"\burl\b",
    "Has a phone number": r"\bphone\b",
    "Mentions money": r"[$£€₹]|\b(?:rs|inr|usd|cash)\b",
    "Prize words": r"\b(?:win|won|winner|prize|free|claim|reward|congratulations)\b",
    "Account/security words": r"\b(?:account|verify|update|login|password|kyc|bank|card)\b",
    "Urgency words": r"\b(?:urgent|immediately|expire[sd]?|suspended|blocked|locked)\b",
}

# common english words + our masking tokens, ignored when counting top words
SKIP_WORDS = list(ENGLISH_STOP_WORDS | {"url", "phone", "num", "email"})

def get_group(row):
    # turn source + label into one readable group name
    if row["source"] == "imc_2025":
        return "Modern scams (2017-23)"
    if row["label"] == 1:
        return "Old spam (2012)"
    return "Legit (2012)"


def load_train():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM clean_messages WHERE split = 'train'", conn)
    conn.close()

    df["group"] = df.apply(get_group, axis=1)
    df["n_words"] = df["clean_text"].str.split().str.len()
    return df


def print_summary(df):
    print("===== training set summary =====")
    summary = df.groupby("group")["n_words"].agg(["count", "mean", "median"]).round(1)
    print(summary.loc[GROUPS].to_string())


def plot_scam_types(df):
    modern = df[df["source"] == "imc_2025"]
    # value_counts skips the 1 message with no scam type
    counts = modern["scam_type"].value_counts().sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(counts.index, counts.values, color=COLORS["Modern scams (2017-23)"])

    # write the number at the end of each bar
    for i, value in enumerate(counts.values):
        ax.text(value + 60, i, f"{value:,}", va="center", fontsize=9)

    ax.set_title("Modern scam texts by type (training set)")
    ax.set_xlabel("Number of messages")
    ax.spines[["top", "right"]].set_visible(False)   # cleaner look
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/1_scam_types.png", dpi=150)
    plt.close(fig)
    print("saved 1_scam_types.png")

def plot_lengths(df):
    # one list of word counts per group, in our fixed order
    data = [df[df["group"] == g]["n_words"] for g in GROUPS]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    box = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.5)

    # color each box with its group color
    for patch, g in zip(box["boxes"], GROUPS):
        patch.set_facecolor(COLORS[g])
    for median_line in box["medians"]:
        median_line.set_color("black")

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(GROUPS)
    ax.set_title("Message length by group (training set, outliers hidden)")
    ax.set_ylabel("Words per message")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/2_message_length.png", dpi=150)
    plt.close(fig)
    print("saved 2_message_length.png")

def plot_whats_inside(df):
    lower = df["clean_text"].str.lower()

    # for each feature: True/False per message
    for name, pattern in FEATURES.items():
        df[name] = lower.str.contains(pattern, regex=True)

    # % of messages in each group that have each feature
    pct = df.groupby("group")[list(FEATURES)].mean().loc[GROUPS] * 100
    print("\n===== % of messages containing each feature =====")
    print(pct.round(1).to_string())

    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(FEATURES))   # one row per feature
    height = 0.25                  # thickness of each bar

    # 3 bars per feature (one per group), shifted up/down so they sit side by side
    for i, g in enumerate(GROUPS):
        values = pct.loc[g].values
        positions = y + (i - 1) * height
        ax.barh(positions, values, height=height, color=COLORS[g], label=g)
        for pos, v in zip(positions, values):
            ax.text(v + 0.8, pos, f"{v:.0f}%", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(list(FEATURES))
    ax.invert_yaxis()              # first feature at the top
    ax.set_xlabel("% of messages in the group")
    ax.set_title("What's inside each group of messages (training set)")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/3_whats_inside.png", dpi=150)
    plt.close(fig)
    print("saved 3_whats_inside.png")

def top_words(texts, n=12):
    # binary=True: count each word once per message, so we get "% of messages that contain it"
    # token_pattern: only words made of 2+ letters (skips numbers, symbols, single letters)
    vec = CountVectorizer(binary=True, stop_words=SKIP_WORDS, token_pattern=r"\b[a-z]{2,}\b")
    X = vec.fit_transform(texts)
    pct = np.asarray(X.mean(axis=0)).ravel() * 100
    words = vec.get_feature_names_out()
    return pd.Series(pct, index=words).sort_values(ascending=False).head(n)


def plot_top_words(df):
    groups = ["Old spam (2012)", "Modern scams (2017-23)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    print("\n===== top words (% of messages containing the word) =====")
    for ax, g in zip(axes, groups):
        top = top_words(df[df["group"] == g]["clean_text"])
        print(f"\n{g}:")
        print(top.round(1).to_string())

        top = top.sort_values()   # biggest at the top of the chart
        ax.barh(top.index, top.values, color=COLORS[g])
        for i, v in enumerate(top.values):
            ax.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=8)
        ax.set_title(g)
        ax.set_xlabel("% of messages containing the word")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Most common words: old spam vs modern scams (training set)")
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/4_top_words.png", dpi=150)
    plt.close(fig)
    print("saved 4_top_words.png")

def stats_tests(df):
    # are the differences in our charts real, or could they be random chance?
    old = df[df["group"] == "Old spam (2012)"]
    modern = df[df["group"] == "Modern scams (2017-23)"]
    legit = df[df["group"] == "Legit (2012)"]
    rows = []

    # 1. chi-square: does each feature depend on old vs modern scam?
    for name, pattern in FEATURES.items():
        has_old = old["clean_text"].str.lower().str.contains(pattern, regex=True)
        has_modern = modern["clean_text"].str.lower().str.contains(pattern, regex=True)
        # 2x2 table: rows = old / modern, columns = has it / doesn't
        table = [[has_old.sum(), (~has_old).sum()],
                 [has_modern.sum(), (~has_modern).sum()]]
        chi2, p, _, _ = chi2_contingency(table)
        phi = np.sqrt(chi2 / (len(old) + len(modern)))   # effect size, 0 = none, 1 = huge
        rows.append({
            "test": "chi-square (old spam vs modern scams)",
            "what": name,
            "other_group": f"{has_old.mean() * 100:.1f}%",
            "modern_scams": f"{has_modern.mean() * 100:.1f}%",
            "p_value": p,
            "effect_size": round(phi, 3),
        })

    # 2. mann-whitney: are modern scams longer? (length is skewed, so no t-test)
    for other_name, other in [("Legit (2012)", legit), ("Old spam (2012)", old)]:
        u, p = mannwhitneyu(other["n_words"], modern["n_words"])
        # chance that a random modern scam is longer than a random message from the other group
        chance_longer = 1 - u / (len(other) * len(modern))
        rows.append({
            "test": f"mann-whitney ({other_name} vs modern scams)",
            "what": "message length (words)",
            "other_group": f"median {other['n_words'].median():.0f}",   # median of the other group
            "modern_scams": f"median {modern['n_words'].median():.0f}",
            "p_value": p,
            "effect_size": f"{chance_longer:.0%} chance modern is longer",
        })

    results = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n===== statistical tests =====")
    print(results.to_string(index=False, formatters={"p_value": "{:.1e}".format}))
    results.to_csv("reports/results_stats.csv", index=False)
    print("saved reports/results_stats.csv")

if __name__ == "__main__":
    df = load_train()
    print_summary(df)
    plot_scam_types(df)
    plot_lengths(df)
    plot_whats_inside(df)
    plot_top_words(df)
    stats_tests(df)