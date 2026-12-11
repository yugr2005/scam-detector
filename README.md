# Catching Today's Scam Texts

CS 439 – Introduction to Data Science – Fall 2026 (Rutgers)
Yug Patel (yp517) and Raj Patel (rap378)

Most spam filters (and most class projects) are trained on SMS data from 2012. We tested how
well that works on modern scam texts (2017–2023), built modern detectors, and stress tested them
on realistic legit alerts and disguised scams. We also built a classifier for the type of scam.

## Research questions

1. How well does a filter trained on 2012 data work on modern scam texts?
2. Can we build a detector that catches modern scams without flagging real bank/delivery texts?
3. Can disguised scams (look-alike characters) fool the detector, and can we defend against it?
4. Can we tell what type of scam a message is (banking, government, delivery, telecom)?

## Key findings

- **Old filters fail on modern scams.** Naive Bayes trained on 2012 data catches 68.5% of 2012
  spam but only 5.2% of modern scams. Logistic Regression catches 61% of modern scams but also
  flags 76% of realistic legit alerts.
- **Modern models catch ~96% of modern scams, but flag 96–98% of realistic legit alerts.** Error
  analysis showed the model learned "company-style writing = scam, casual chat = legit", because
  every legit training message is a 2012 personal text.
- **Only modern legit data helps.** Removing link/phone/number tokens barely helped (98% -> 95%),
  stricter thresholds only traded missed scams for fewer false alarms, but adding ~100 modern legit
  examples from other categories lowered false alarms to ~61% with no loss in scams caught. It
  plateaus, which points to needing more varied modern legit data.
- **Disguises:** digit look-alikes ("cl1ck") had no effect because our masking turns digits into a
  NUM token. Cyrillic look-alike letters hurt the Decision Tree (94.6% -> 75.2%) and character
  n-grams (95.4% -> 86.6%) the most, which was the opposite of what we expected. A simple cleanup
  step that maps look-alikes back to normal letters fully restores performance.
- **Our masking step mattered.** Without it, the model scored higher but was relying on the
  dataset's privacy tags (`<DATE_TIME>`, `<NAMED_ENTITY>`), which real scams don't have. On scams
  with the tags removed, the masked model caught more (94.1% vs 92.5%). The cost is a few more
  false alarms, since numbers become a scam signal.
- **Scam type classifier:** Logistic Regression reaches macro F1 0.922 on 4 types; most mistakes are
  banking scams predicted as government/telecom, often because the categories overlap.

The full story of what we tried, including what didn't work, is in our final report.

## How to run it

**Needs Python 3.12** (check with `python3 --version`). Older versions can not install the library
versions in `requirements.txt`. No API key is needed (see the note below).

```bash
# 1. go into the project folder
#    from CodeBench: the folder is called Data-Science-Final-Project
cd Data-Science-Final-Project
#    or from GitHub: git clone https://github.com/yugr2005/scam-detector.git
#    and then: cd scam-detector

# 2. create and activate a virtual environment (with python 3.12)
python3.12 -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate

# 3. install the exact library versions we used
pip install -r requirements.txt

# 4. run the whole project (takes about 4 minutes on a laptop)
python src/run_all.py
```

`run_all.py` runs every script in order and stops with a clear message if any step fails. All
results go to `reports/` (CSV tables) and `reports/figures/` (charts). Every random step uses a fixed
seed (`random_state=42`), so you should get the same numbers we report.

You can also run any single script from the main folder, for example `python src/evaluate_models.py`,
as long as the database has been built first (steps 1–6 below).

**About the Gemini API:** we used Google Gemini once to generate 199 realistic legit text messages for
testing. They are saved in `data/processed/legit_alerts.csv`, and `make_legit_alerts.py` just loads
that file when it exists, so the API is never called.

## What each script does

| # | Script | What it does | Output |
|---|---|---|---|
| 1 | `download_data.py` | Downloads both datasets (skips files that already exist, they are already in the repo) | `data/raw/` |
| 2 | `build_database.py` | Loads both datasets into one SQLite table | `raw_messages` table |
| 3 | `clean_data.py` | English only, removes duplicates, regex masking of links/phones/emails/numbers | `clean_messages` table |
| 4 | `make_splits.py` | Stratified 80/20 train/test split, saved in the database | `split` column |
| 5 | `make_disguised.py` | 500 test scams disguised with digit and Cyrillic look-alikes + the cleanup function | `disguised_scams` table |
| 6 | `make_legit_alerts.py` | Loads the 199 saved legit alerts into the database | `legit_alerts` table |
| 7 | `eda.py` | Charts and chi-square tests on the training set | figures 1–4, `results_stats.csv` |
| 8 | `old_filter.py` | Experiment 1: filter trained on 2012 data only | `results_old_filter.csv` |
| 9 | `train_models.py` | Experiment 2: 3 algorithms × 5 feature strategies, 5-fold cross-validation | `results_cv.csv` |
| 10 | `evaluate_models.py` | Shortlisted models on the test set + legit alerts | `results_test.csv` |
| 11 | `error_analysis.py` | What the best model learned and why it flags legit alerts | figure 5 |
| 12 | `fix_attempts.py` | Three attempts to reduce false alarms | figure 6, `results_fixes.csv` |
| 13 | `stress_tests.py` | Disguise attacks with and without cleanup | `results_disguise.csv` |
| 14 | `ablation.py` | Same model with and without our masking step | `results_ablation.csv` |
| 15 | `scam_types.py` | Multi-class scam type classifier + confusion matrix | figure 7, `results_scam_types_*.csv` |
| – | `run_all.py` | Runs steps 1–15 in order | |
| – | `test_masking.py` | Prints our masking function on a few examples | |

## Project structure

```
scam-detector/
├── data/
│   ├── raw/              original datasets (CC BY 4.0, see data/README.md)
│   └── processed/        legit_alerts.csv (+ scam_texts.db, built by the scripts)
├── src/                  all Python scripts
├── reports/
│   ├── figures/          charts used in the report
│   └── results_*.csv     every result table
├── requirements.txt      exact library versions
└── CONTRIBUTIONS.md      who did what
```

## Data

- **UCI SMS Spam Collection (2012)**: 5,574 texts labeled legit or spam.
  https://archive.ics.uci.edu/dataset/228/sms+spam+collection (CC BY 4.0)
- **Fishing for Smishing (IMC 2025)**: 33,869 user-reported scam texts with scam types.
  https://github.com/reportsmishing/Smishing-Dataset-IMC25 (CC BY 4.0)

After cleaning: 20,570 messages (15,432 modern scams, 4,518 legit, 620 old spam). Details and
citations are in [`data/README.md`](data/README.md).

## Tools

Python, pandas, NumPy, scikit-learn, SciPy, matplotlib, SQLite, Google Gemini API (one-time generation
of test messages).

## References

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the Study of SMS Spam
  Filtering: New Collection and Results. ACM DocEng.
- Agarwal, S., Papasavva, A., Suarez-Tangil, G., & Vasek, M. (2025). Fishing for Smishing:
  Understanding SMS Phishing Infrastructure and Strategies by Mining Public User Reports. ACM IMC.