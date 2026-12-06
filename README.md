# Catching Today's Scam Texts

CS 439 – Introduction to Data Science – Fall 2026 (Rutgers)
Yug Patel and Raj Patel

Most spam filters (and most class projects) are trained on SMS data from 2012.
We test how well that works on modern scam texts, and try to build a detector that
catches modern scams, doesn't flag real bank/delivery texts, and can't be fooled
by simple disguise tricks like "upd@te" or "cl1ck".

## Setup

1. Create and activate a virtual environment:
   python3 -m venv venv
   source venv/bin/activate

2. Install the libraries:
   pip install -r requirements.txt

3. Create a file called `.env` in the main folder with your Gemini API key:
   GEMINI_API_KEY=your_key_here

4. Download the datasets (saved into data/raw/):
   python src/download_data.py

5. Build the database (saved to data/processed/scam_texts.db):
   python src/build_database.py

6. Clean the data and make the train/test split:
   python src/clean_data.py
   python src/make_splits.py

7. Build the test sets (disguised scams + legit alerts):
   python src/make_disguised.py
   python src/make_legit_alerts.py
   (legit_alerts.csv is already in the repo, so this won't call Gemini again)

## Project structure

- data/raw/ – original datasets (downloaded by our script, not uploaded to GitHub)
- data/processed/ – our SQLite database
- src/ – all our Python scripts
- app/ – Streamlit app
- reports/figures/ – charts for the report

## Datasets

- UCI SMS Spam Collection (2012): https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Fishing for Smishing (IMC 2025): https://github.com/reportsmishing/Smishing-Dataset-IMC25

## Status

Work in progress.