# reads raw_messages, cleans it, and saves clean_messages
# run from the main project folder: python src/clean_data.py

import re
import html
import sqlite3
import pandas as pd

DB_PATH = "data/processed/scam_texts.db"


def show_counts(df, step):
    # print how many messages we have per source after each cleaning step
    print(f"\nafter {step}: {len(df)} messages")
    print(df.groupby(["source", "label"]).size().reset_index(name="count").to_string(index=False))

# tags in the IMC data that hid some kind of number (bank numbers, IDs, etc.)
NUMBER_TAGS = r"<(US_DRIVER_LICENSE|US_BANK_NUMBER|UK_NHS|US_SSN|CREDIT_CARD|US_PASSPORT|US_ITIN|MEDICAL_LICENSE|IP_ADDRESS|CRYPTO)>"


def mask_text(text):
    # makes links / emails / phones / numbers look the same in both datasets,
    # so the model can't tell which dataset a message came from just by its formatting

    # 0. uci stores its own placeholders as html codes (&lt;#&gt; means <#>),
    #    error analysis showed the model learned "lt gt" = legit, so decode them first
    text = html.unescape(text)
    text = re.sub(r"<(?:#|DECIMAL|TIME)>", " NUM ", text)   # uci's hidden numbers/times

    # 1. emails first (otherwise "gmail.com" inside an email would get caught as a link)
    text = re.sub(r"<EMAIL_ADDRESS>|<EMAIL>|\S+@\S+\.\w+", " EMAIL ", text)

    # 2. links: imc's <URL> tag, http(s) links, www links, and bare ones like bit.ly/abc
    text = re.sub(r"<URL>|https?://\S+|www\.\S+", " URL ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b[\w-]+\.(com|net|org|ly|co|uk|in|info|xyz|biz|me|io)\b\S*", " URL ", text, flags=re.IGNORECASE)

    # 3. phone numbers: imc's tag, or 9+ digits that can have spaces/dashes in between
    text = re.sub(r"<PHONE_NUMBER>|\+?\d[\d\s\-]{7,}\d", " PHONE ", text)

    # 4. tags that hid numbers -> NUM
    text = re.sub(NUMBER_TAGS, " NUM ", text)

    # 5. every other tag (<DATE_TIME>, <NAMED_ENTITY>, <LOCATION>...) -> remove,
    #    because uci never had these so keeping them would give the model a shortcut
    text = re.sub(r"<[A-Z_]+>", " ", text)

    # 6. any numbers that are left (like 500 or 2,000.50) -> NUM
    text = re.sub(r"\d+([.,]\d+)*", " NUM ", text)

    # 7. squash multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()
    return text


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)

    # read the whole raw table into pandas
    df = pd.read_sql("SELECT * FROM raw_messages", conn)
    show_counts(df, "loading")

    # 1. keep only english messages
    df = df[df["language"] == "English"]
    show_counts(df, "keeping english only")

    # 2. remove extra spaces at the start/end, then drop any empty messages
    df["text"] = df["text"].str.strip()
    df = df[df["text"] != ""]
    show_counts(df, "removing empty messages")

    # 3. remove exact duplicate messages inside the same dataset
    df = df.drop_duplicates(subset=["source", "text"])
    show_counts(df, "removing duplicates")

    # 4. mask links / emails / phones / numbers (new column, original text is kept)
    df["clean_text"] = df["text"].apply(mask_text)
    df = df[df["clean_text"] != ""]
    show_counts(df, "masking")

    # 5. remove duplicates again: many scams were the same message with a
    #    different link or number, after masking they are identical
    df = df.drop_duplicates(subset=["source", "clean_text"])
    show_counts(df, "removing duplicates after masking")

    # 6. same clean text with different labels would confuse the model -> drop them
    labels_per_text = df.groupby("clean_text")["label"].nunique()
    conflicts = labels_per_text[labels_per_text > 1].index
    print(f"\nmessages with conflicting labels: {len(conflicts)}")
    df = df[~df["clean_text"].isin(conflicts)]

    # 7. same message in both datasets -> keep just one copy
    df = df.drop_duplicates(subset=["clean_text"])
    show_counts(df, "removing duplicates across datasets")

    # 8. save to the database as a new table
    df = df.rename(columns={"id": "raw_id"})
    df = df[["raw_id", "text", "clean_text", "label", "source", "era", "scam_type", "report_date"]]
    df.to_sql("clean_messages", conn, if_exists="replace", index=False)
    print(f"\nsaved {len(df)} messages to clean_messages")

    conn.close()