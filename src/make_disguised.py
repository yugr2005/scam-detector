# takes real scams from the TEST split and disguises them like scammers do
# (click -> cl1ck, update -> upd@te), then saves them in a table: disguised_scams
# also has undo_disguise(), our "cleanup" defense we test later
# run from the main project folder: python src/make_disguised.py

import re
import random
import sqlite3
import pandas as pd

DB_PATH = "data/processed/scam_texts.db"

# letter -> look-alike character
LOOKALIKES = {"a": "@", "o": "0", "e": "3", "i": "1", "s": "$"}

# cyrillic letters that look EXACTLY like english ones on screen (homoglyphs)
# written as unicode codes because the real characters look identical to english
CYRILLIC = {
    "a": "\u0430",  # cyrillic а
    "o": "\u043e",  # cyrillic о
    "e": "\u0435",  # cyrillic е
    "i": "\u0456",  # cyrillic і
    "s": "\u0455",  # cyrillic ѕ
    "c": "\u0441",  # cyrillic с
    "p": "\u0440",  # cyrillic р
}

# words scam filters usually look for, so scammers disguise these first
TRIGGER_WORDS = {
    "account", "verify", "click", "update", "blocked", "suspended", "urgent",
    "bank", "payment", "package", "delivery", "login", "confirm", "prize",
    "claim", "free", "link", "password", "security", "locked", "refund",
    "card", "details", "immediately", "customer", "dear", "winner", "reward",
}


def disguise_word(word):
    # swap the first letter in the word that has a look-alike
    for i, ch in enumerate(word):
        if ch.lower() in LOOKALIKES:
            return word[:i] + LOOKALIKES[ch.lower()] + word[i + 1:]
    return word  # no swappable letter, leave it


def disguise_text(text):
    words = text.split(" ")
    new_words = []
    for word in words:
        # only touch normal words (letters only, 4+ long), skip tags like <URL> and numbers
        if word.isalpha() and len(word) >= 4:
            if word.lower() in TRIGGER_WORDS or random.random() < 0.3:
                word = disguise_word(word)
        new_words.append(word)
    return " ".join(new_words)

def cyrillic_text(text, rate):
    # swaps every lowercase letter that has a cyrillic twin, in the chosen words
    # rate = chance a normal (non-trigger) word gets disguised: 0.3 = partial, 1.0 = every word
    new_words = []
    for word in text.split(" "):
        if word.isalpha() and len(word) >= 4:
            if word.lower() in TRIGGER_WORDS or random.random() < rate:
                word = "".join(CYRILLIC.get(ch, ch) for ch in word)
        new_words.append(word)
    return " ".join(new_words)

def undo_disguise(text):
    # our defense: turn look-alikes back into normal letters
    # step 1: cyrillic twins -> english letters (unicode normalization)
    to_english = {cyr: eng for eng, cyr in CYRILLIC.items()}
    text = "".join(to_english.get(ch, ch) for ch in text)

    # step 2: digit/symbol look-alikes, only when they touch a letter
    # (so "cl1ck" is fixed but "$500" is not)
    reverse = {"@": "a", "0": "o", "3": "e", "1": "i", "$": "s"}
    pattern = r"(?<=[A-Za-z])[@031$]|[@031$](?=[A-Za-z])"
    return re.sub(pattern, lambda m: reverse[m.group()], text)


if __name__ == "__main__":
    random.seed(42)  # same disguises every time we run it

    conn = sqlite3.connect(DB_PATH)
    test_scams = pd.read_sql(
        "SELECT raw_id, text FROM clean_messages WHERE split = 'test' AND source = 'imc_2025'",
        conn,
    )

    # 500 random test scams
    sample = test_scams.sample(500, random_state=42)
    sample["disguised_text"] = sample["text"].apply(disguise_text)
    # harder attack: cyrillic look-alikes (our number masking can't see these)
    sample["cyrillic_partial"] = sample["text"].apply(lambda t: cyrillic_text(t, 0.3))
    sample["cyrillic_full"] = sample["text"].apply(lambda t: cyrillic_text(t, 1.0))

    sample.to_sql("disguised_scams", conn, if_exists="replace", index=False)
    print(f"saved {len(sample)} disguised scams to disguised_scams")

    # show a few so we can check them by eye
    for _, row in sample.head(3).iterrows():
        print("\nORIGINAL: ", row["text"][:120])
        print("DISGUISED:", row["disguised_text"][:120])
        print("CYRILLIC: ", row["cyrillic_full"][:120])
        print("UNDONE:   ", undo_disguise(row["cyrillic_full"])[:120] == row["text"][:120])

    conn.close()