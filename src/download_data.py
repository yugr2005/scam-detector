# downloads our two datasets into data/raw/
# run from the main project folder: python src/download_data.py

import os
import zipfile
import requests

RAW_DIR = "data/raw"

# UCI SMS Spam Collection (2012) - zip file
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

# Fishing for Smishing dataset (IMC 2025) - real scam texts reported by people
# using the "raw" github link
IMC_URL = "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/main/dataset/final_dataset_output.csv"


def download_file(url, save_path):
    # skipping if we alr downloaded it before
    if os.path.exists(save_path):
        print(f"already have {save_path}, skipping")
        return

    print(f"downloading {url} ...")
    response = requests.get(url, timeout=60)

    # stopping the script with an error if the website said something went wrong
    response.raise_for_status()

    # "wb" = write bytes, since files like .zip are not plain text
    with open(save_path, "wb") as f:
        f.write(response.content)

    size_kb = os.path.getsize(save_path) / 1024
    print(f"saved {save_path} ({size_kb:.0f} KB)")

def get_uci_data():
    zip_path = os.path.join(RAW_DIR, "sms_spam_collection.zip")
    data_path = os.path.join(RAW_DIR, "SMSSpamCollection")

    download_file(UCI_URL, zip_path)

    # the zip has 2 files (the data + a readme), we only need the data file
    if not os.path.exists(data_path):
        with zipfile.ZipFile(zip_path) as z:
            print("files inside the zip:", z.namelist())
            z.extract("SMSSpamCollection", RAW_DIR)
        print(f"extracted {data_path}")
    else:
        print(f"already have {data_path}, skipping")

def get_imc_data():
    # renaming it to something clearer than "final_dataset_output.csv"
    data_path = os.path.join(RAW_DIR, "imc25_smishing.csv")
    download_file(IMC_URL, data_path)

if __name__ == "__main__":
    # make sure data/raw exists (exist_ok=True means no error if it's already there)
    os.makedirs(RAW_DIR, exist_ok=True)

    print("--- UCI SMS Spam Collection ---")
    get_uci_data()

    print("--- Fishing for Smishing (IMC 2025) ---")
    get_imc_data()