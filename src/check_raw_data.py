# quick look at both raw datasets to make sure they loaded correctly

import csv
import pandas as pd

# ---------- UCI (2012) ----------
# tab separated, no header row, so we give the column names ourselves
# quoting=csv.QUOTE_NONE: some messages contain " characters, and without this
# pandas thinks they start a quoted section and glues lines together
uci = pd.read_csv(
    "data/raw/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "text"],
    quoting=csv.QUOTE_NONE,
)

print("===== UCI SMS Spam (2012) =====")
print("rows, columns:", uci.shape)
print(uci["label"].value_counts())
print("duplicate messages:", uci["text"].duplicated().sum())
print()

# ---------- IMC (2025) ----------
# encoding_errors="replace" swaps any broken characters instead of crashing
imc = pd.read_csv("data/raw/imc25_smishing.csv", encoding_errors="replace")

print("===== Fishing for Smishing (IMC 2025) =====")
print("rows, columns:", imc.shape)
print("columns:", list(imc.columns))
print()
print("top 5 languages:")
print(imc["language"].value_counts().head(5))
print()

english = imc[imc["language"] == "English"]
print("english rows:", len(english))
print("unique english messages:", english["text"].nunique())
print()
print("scam types (english):")
print(english["scam_type"].value_counts())
print()

print("3 random english examples:")
for msg in english["text"].sample(3, random_state=1):
    print("-", msg[:150])