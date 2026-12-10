# exploratory data analysis on the TRAINING set only (test set stays unseen)
# prints summary stats and saves charts to reports/figures/

import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from scipy.stats import chi2_contingency

DB_PATH = "data/processed/scam_texts.db"
FIG_DIR = "reports/figures"

GROUPS = ["Legit (2012)", "Old spam (2012)", "Modern scams (2017-23)"]
COLORS = {
    "Legit (2012)": "#257de0",           
    "Old spam (2012)": "#f47230",       
    "Modern scams (2017-23)": "#00b894",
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

plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"

def finish_chart(fig, axes, filename):

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/{filename}", dpi = 150)
    plt.close(fig)
    print(f"saved {filename}")

def get_group(row):
    if row["source"] == "imc_2025":
        return "Modern scams (2017-23)"
    if row["label"] == 1:
        return "Old spam (2012)"
    return "Legit (2012)"

def load_train():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM clean_messages WHERE split = 'train'", conn)
    conn.close()

    df["group"] = df.apply(get_group, axis = 1)
    df["n_words"] = df["clean_text"].str.split().str.len()
    return df

def print_summary(df):
    print("===== training set summary =====")
    summary = df.groupby("group")["n_words"].agg(["count", "mean", "median"]).round(1)
    print(summary.loc[GROUPS].to_string())

def plot_scam_types(df):
    modern = df[df["source"] == "imc_2025"]
    counts = modern["scam_type"].value_counts().sort_values()
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(counts.index, counts.values, color=COLORS["Modern scams (2017-23)"])

    for i, value in enumerate(counts.values):
        ax.text(value + 50, i, f"{value:,} ({value / total:.1%})", va="center", fontsize=9)

    ax.set_xlim(0, counts.max() * 1.25)   
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("Modern scam texts by type (training set)")
    ax.set_xlabel("Number of messages")
    finish_chart(fig, [ax], "1_scam_types.png")

def plot_lengths(df):
    data = [df[df["group"] == g]["n_words"] for g in GROUPS]

    fig, ax = plt.subplots(figsize = (8, 4.5))
    box = ax.boxplot(data, patch_artist = True, showfliers = False, widths = 0.5)

    for patch, g in zip(box["boxes"], GROUPS):
        patch.set_facecolor(COLORS[g])
    for median_line in box["medians"]:
        median_line.set_color("black")

    for i, values in enumerate(data):
        ax.text(i + 1.3, values.median(), f"median {values.median():.0f}", va = "center", fontsize = 9)

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(GROUPS)
    ax.grid(axis = "y", alpha = 0.3)
    ax.set_title("Message length by group (training set, outliers hidden)")
    ax.set_ylabel("Words per message")
    finish_chart(fig, [ax], "2_message_length.png")


def plot_whats_inside(df):
    lower = df["clean_text"].str.lower()

    for name, pattern in FEATURES.items():
        df[name] = lower.str.contains(pattern, regex = True)

    pct = df.groupby("group")[list(FEATURES)].mean().loc[GROUPS] * 100
    print("\n % of messages containing each feature: ")
    print(pct.round(1).to_string())

    fig, ax = plt.subplots(figsize = (9, 6))
    y = np.arange(len(FEATURES))   
    height = 0.25                

    for i, g in enumerate(GROUPS):
        values = pct.loc[g].values
        positions = y + (i - 1) * height
        ax.barh(positions, values, height = height, color = COLORS[g], label = g)
        for pos, v in zip(positions, values):
            ax.text(v + 0.8, pos, f"{v:.0f}%", va = "center", fontsize = 8)

    ax.set_yticks(y)
    ax.set_yticklabels(list(FEATURES))
    ax.invert_yaxis()              
    ax.set_xlim(0, 70)            
    ax.grid(axis = "x", alpha = 0.3)
    ax.set_xlabel("% of messages in the group")
    ax.set_title("What's inside each group of messages (training set)")
    ax.legend(loc = "lower right", frameon = False)
    finish_chart(fig, [ax], "3_whats_inside.png")


def top_words(texts, n = 15):
    # % of messages that contain each word (a word counts once per message)
    vectorizer = CountVectorizer(binary = True, stop_words = SKIP_WORDS)
    counts = vectorizer.fit_transform(texts)
    pct = counts.mean(axis = 0).A1 * 100   # .A1 turns the result into a normal 1D array
    words = vectorizer.get_feature_names_out()
    
    return pd.Series(pct, index = words).sort_values(ascending = False).head(n)


def plot_top_words(df):
    groups = ["Old spam (2012)", "Modern scams (2017-23)"]
    fig, axes = plt.subplots(1, 2, figsize = (11, 5))

    print("\n % of messages containing each word: ")

    for ax, g in zip(axes, groups):
        top = top_words(df[df["group"] == g]["clean_text"])
        print(f"\n{g}:")
        print(top.round(1).to_string())

        top = top.sort_values() 
        ax.barh(top.index, top.values, color = COLORS[g])
        for i, v in enumerate(top.values):
            ax.text(v + 0.5, i, f"{v:.0f}%", va = "center", fontsize = 8)
        ax.set_xlim(0, top.max() * 1.2)  
        ax.grid(axis = "x", alpha = 0.3)
        ax.set_title(g)
        ax.set_xlabel("% of messages containing the word")

    fig.suptitle("Most common words: old spam vs modern scams (training set)", fontsize = 13, fontweight = "bold")
    finish_chart(fig, axes, "4_top_words.png")

def stats_tests(df):
    old = df[df["group"] == "Old spam (2012)"]
    modern = df[df["group"] == "Modern scams (2017-23)"]
    rows = []

    # chi-square test: are the differences in chart 3 real, or could they be random chance?
    for name, pattern in FEATURES.items():
        has_old = old["clean_text"].str.lower().str.contains(pattern, regex = True)
        has_modern = modern["clean_text"].str.lower().str.contains(pattern, regex = True)
        
        # 2x2 table: rows = old / modern, columns = has it / doesn't
        table = [[has_old.sum(), (~has_old).sum()],
                 [has_modern.sum(), (~has_modern).sum()]]
        chi2, p, _, _ = chi2_contingency(table)
        phi = np.sqrt(chi2 / (len(old) + len(modern)))  

        rows.append({
            "test": "chi-square (old spam vs modern scams)",
            "what": name,
            "old_spam": f"{has_old.mean() * 100:.1f}%",
            "modern_scams": f"{has_modern.mean() * 100:.1f}%",
            "p_value": p,
            "effect_size": round(phi, 3),
        })

    results = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n statistical tests ")
    print(results.to_string(index = False, formatters = {"p_value": "{:.1e}".format}))
    results.to_csv("reports/results_stats.csv", index = False)
    print("saved reports/results_stats.csv")

if __name__ == "__main__":

    df = load_train()
    print_summary(df)
    plot_scam_types(df)
    plot_lengths(df)
    plot_whats_inside(df)
    plot_top_words(df)
    stats_tests(df)