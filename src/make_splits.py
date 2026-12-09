# splits clean_messages into train (80%) and test (20%) and saves it as a "split" column
# every later script uses this same split so all our comparisons are fair
# run from the main project folder: python src/make_splits.py

import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split

DB_PATH = "data/processed/scam_texts.db"

if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM clean_messages", conn)

    # stratify on source + label together, so imc scams, uci legit and uci spam
    # each get split 80/20 on their own (uci spam is small, we don't want bad luck)
    groups = df["source"] + "_" + df["label"].astype(str)

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,       # 20% for testing
        stratify=groups,
        random_state=42,     # same split every time we run it (and same for Raj)
    )

    # write the split back as a column
    df["split"] = "train"
    df.loc[test_df.index, "split"] = "test"

    df.to_sql("clean_messages", conn, if_exists="replace", index=False)

    print(df.groupby(["source", "label", "split"]).size().reset_index(name="count").to_string(index=False))
    conn.close()