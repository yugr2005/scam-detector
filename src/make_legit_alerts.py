# uses gemini to write realistic LEGIT automated texts (bank alerts, deliveries, codes...)
# we only use these for TESTING false alarms, never for training
# saves to data/processed/legit_alerts.csv (committed to git so our test set never changes)
# run from the main project folder: python src/make_legit_alerts.py

import os
import re
import time
import sqlite3
import pandas as pd
from dotenv import load_dotenv
from google import genai

DB_PATH = "data/processed/scam_texts.db"
CSV_PATH = "data/processed/legit_alerts.csv"
MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
PER_CATEGORY = 20

CATEGORIES = [
    "bank or credit card purchase alerts",
    "real fraud alerts from a bank asking the customer to confirm a transaction",
    "package delivery updates from USPS, UPS, FedEx or Amazon",
    "one-time verification or login codes from apps and websites",
    "doctor, dentist or other appointment reminders",
    "pharmacy prescription ready or refill reminders",
    "utility, phone or internet bill reminders and payment confirmations",
    "flight, train or hotel booking updates",
    "payment app notifications like Venmo, Zelle or PayPal money received",
    "school, university or workplace notices",
]


def ask_gemini(client, prompt, max_rounds=3):
    # each round, try every model in order; return the first one that answers
    # if all of them are busy, wait and do another round
    for round_num in range(1, max_rounds + 1):
        for model in MODELS:
            try:
                response = client.models.generate_content(model=model, contents=prompt)
                return response.text, model
            except Exception as e:
                print(f"  {model} failed ({str(e)[:40]}...)")
        wait = 30 * round_num
        print(f"  all models busy, waiting {wait}s")
        time.sleep(wait)
    raise RuntimeError("all gemini models kept failing, try again later")


def parse_lines(text):
    # gemini returns one message per line, sometimes with "1." or "-" in front, remove those
    messages = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip()
        if len(line) > 20:   # skip empty lines or short junk
            messages.append(line)
    return messages


if __name__ == "__main__":
    if os.path.exists(CSV_PATH):
        print(f"already have {CSV_PATH}, skipping generation")
        alerts = pd.read_csv(CSV_PATH)
    else:
        load_dotenv()
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

        rows = []
        for category in CATEGORIES:
            print(f"generating: {category}")
            prompt = (
                f"Write {PER_CATEGORY} different realistic, legitimate automated text messages "
                f"a customer in the US might receive. Type: {category}. "
                "Make them varied: different companies, amounts, dates, wording and lengths. "
                "Include links or phone numbers where a real message would. "
                "Output exactly one message per line, no numbering, no extra text."
            )
            text, model_used = ask_gemini(client, prompt)
            print(f"  done with {model_used}")
            for msg in parse_lines(text):
                rows.append({"category": category, "text": msg, "model": model_used})
            time.sleep(15)  # free tier only allows a few requests per minute

        alerts = pd.DataFrame(rows).drop_duplicates(subset=["text"])
        alerts.to_csv(CSV_PATH, index=False)
        print(f"saved {len(alerts)} alerts to {CSV_PATH}")

    # also put them in the database next to everything else
    conn = sqlite3.connect(DB_PATH)
    alerts.to_sql("legit_alerts", conn, if_exists="replace", index=False)
    conn.close()

    print("\nmessages per category:")
    print(alerts["category"].value_counts().to_string())
    print("\n5 random examples:")
    for msg in alerts["text"].sample(5, random_state=1):
        print("-", msg)