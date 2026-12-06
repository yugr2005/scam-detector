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
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            text           TEXT NOT NULL,
            label          INTEGER NOT NULL,   -- 1 = scam/spam, 0 = legit
            original_label TEXT,               -- label exactly as the dataset had it
            source         TEXT NOT NULL,      -- 'uci_2012' or 'imc_2025'
            era            TEXT NOT NULL,      -- 'old' or 'modern'
            language       TEXT,
            scam_type      TEXT,               -- only IMC has this
            report_date    TEXT                -- only IMC has this
        )
    """)
    conn.commit()
    print("created empty table: raw_messages")

def load_uci(conn):

    uci = pd.read_csv(
        "data/raw/SMSSpamCollection",
        sep="\t",
        header=None,
        names=["original_label", "text"],
        quoting=csv.QUOTE_NONE,
    )

    # build the columns our table needs
    # spam -> 1, ham -> 0 (for model training)
    uci["label"] = (uci["original_label"] == "spam").astype(int)
    uci["source"] = "uci_2012"
    uci["era"] = "old"
    uci["language"] = "English"
    uci["scam_type"] = None
    uci["report_date"] = None

    # append = add rows into our existing table (keeps the columns/types we defined)
    # index=False = don't save pandas' row numbers as an extra column
    uci.to_sql("raw_messages", conn, if_exists="append", index=False)
    print(f"loaded {len(uci)} UCI messages")

if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    create_table(conn)
    load_uci(conn)
    conn.close()