# Data

## Raw datasets (data/raw/)

Both datasets are included here so the project runs even if the original links go down.
Both are licensed CC BY 4.0, which allows sharing with credit. `src/download_data.py` can
re-download them from the original sources.

| File | Dataset | Source | License |
|---|---|---|---|
| `SMSSpamCollection.tsv` | UCI SMS Spam Collection (2012): 5,574 English texts labeled ham (legit) or spam (we added .tsv to the original file name) | https://archive.ics.uci.edu/dataset/228/sms+spam+collection | CC BY 4.0 |
| `imc25_smishing.csv` | Fishing for Smishing (IMC 2025): 33,869 user-reported scam texts with scam type labels (renamed from `final_dataset_output.csv`) | https://github.com/reportsmishing/Smishing-Dataset-IMC25 | CC BY 4.0 |

Citations:
- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. ACM DocEng. Dataset DOI: 10.24432/C5CC84
- Agarwal, S., Papasavva, A., Suarez-Tangil, G., & Vasek, M. (2025). Fishing for Smishing: Understanding SMS Phishing Infrastructure and Strategies by Mining Public User Reports. ACM IMC. DOI: 10.1145/3730567.3764431

## Data we made (data/processed/)

| File | What it is |
|---|---|
| `legit_alerts.csv` | 199 realistic legit automated texts (bank alerts, deliveries, codes...) written by Google Gemini (gemini-3.5-flash-lite) in Dec 2026. We read all 200 and removed 1 that described a known scam pattern. Used for TESTING only. Saved here so nobody needs a Gemini API key. |
| `scam_texts.db` | SQLite database built by our scripts (not in the repo, rebuilt by `python src/run_all.py`) |

The disguised scam test set is not a file: `src/make_disguised.py` rebuilds it the same way every time (fixed random seed).