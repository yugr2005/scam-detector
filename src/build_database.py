# loads both raw datasets into one SQLite table: raw_messages

import csv
import sqlite3
import pandas as pd

DB_PATH = "data/processed/scam_texts.db"

def create_table(conn):
    # delete the old table first, so if we run this script twice, we don't end up with every message loaded twice
    conn.execute("DROP TABLE IF EXISTS raw_messages")

    conn.execute("""
        CREATE TABLE raw_messages (
            id         INTEGER PRIMARY KEY,
            text       TEXT NOT NULL,
            label      INTEGER NOT NULL,   -- 1 = scam/spam, 0 = legit
            source     TEXT NOT NULL,      -- 'uci_2012' or 'imc_2025'
            era        TEXT NOT NULL,      -- 'old' or 'modern'
            language   TEXT,
            scam_type  TEXT                -- only IMC has this
        )
    """)
    conn.commit()
    print("created empty table: raw_messages")


def load_uci(conn):

    uci = pd.read_csv(
        "data/raw/SMSSpamCollection.tsv",
        sep = "\t",
        header = None,
        names = ["spam_or_ham", "text"],
        quoting = csv.QUOTE_NONE,
    )

    # spam -> 1, ham -> 0 (for model training)
    uci["label"] = (uci["spam_or_ham"] == "spam").astype(int)
    uci["source"] = "uci_2012"
    uci["era"] = "old"
    uci["language"] = "English"
    uci["scam_type"] = None
    uci = uci.drop(columns=["spam_or_ham"])

    uci.to_sql("raw_messages", conn, if_exists = "append", index = False)
    print(f"loaded {len(uci)} UCI messages")

def load_imc(conn):
    imc = pd.read_csv("data/raw/imc25_smishing.csv", encoding_errors = "replace")

    # dropping any rows with no message
    before = len(imc)
    imc = imc.dropna(subset=["text"])
    print(f"dropped {before - len(imc)} IMC rows with no text")

    # building a new dataframe with only the columns our table needs
    imc_table = pd.DataFrame({
        "text": imc["text"],
        "label": 1,                         
        "source": "imc_2025",
        "era": "modern",
        "language": imc["language"],
        "scam_type": imc["scam_type"],
    })

    imc_table.to_sql("raw_messages", conn, if_exists = "append", index = False)
    print(f"loaded {len(imc_table)} IMC messages")

if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    create_table(conn)
    load_uci(conn)
    load_imc(conn)
    conn.close()