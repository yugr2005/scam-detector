# runs the whole project in the right order with one command
# run from the main project folder: python src/run_all.py

import subprocess
import sys
import time

STEPS = [
    "src/download_data.py",      # 1. get both datasets (skips if already downloaded)
    "src/build_database.py",     # 2. load them into sqlite (raw_messages)
    "src/clean_data.py",         # 3. clean + mask (clean_messages)
    "src/make_splits.py",        # 4. 80/20 train/test split
    "src/make_disguised.py",     # 5. disguised scam test set
    "src/make_legit_alerts.py",  # 6. legit alert test set (uses the saved csv, no API key needed)
    "src/eda.py",                # 7. charts
    "src/old_filter.py",         # 8. experiment 1: filter trained on 2012 data only
    "src/train_models.py",       # 9. experiment 2: 5-fold cross-validation comparison
    "src/evaluate_models.py",    # 10. test set + legit alerts
    "src/error_analysis.py",     # 11. why the model flags legit alerts
    "src/fix_attempts.py",       # 12. attempts to reduce false alarms
    "src/stress_tests.py",       # 13. disguise attacks
    "src/ablation.py",           # 14. masking on vs off
    "src/scam_types.py",         # 15. scam type classifier
]

start = time.time()
for step in STEPS:
    print(f"\n{'=' * 60}\nRUNNING {step}\n{'=' * 60}")
    # sys.executable = the same python we're running now (so it uses our venv)
    result = subprocess.run([sys.executable, step])
    if result.returncode != 0:
        print(f"\nSTOPPED: {step} failed, fix it and run again")
        sys.exit(1)

print(f"\nall {len(STEPS)} steps finished in {time.time() - start:.0f} seconds")