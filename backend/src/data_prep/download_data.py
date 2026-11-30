import os
import urllib.request
import zipfile
import subprocess
import sys

# Ensure required packages are installed
def install_packages():
    print("Checking/installing required packages (ucimlrepo, pandas)...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ucimlrepo", "pandas"])

try:
    from ucimlrepo import fetch_ucirepo
    import pandas as pd
except ImportError:
    install_packages()
    from ucimlrepo import fetch_ucirepo
    import pandas as pd

# Define paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
os.makedirs(RAW_DATA_DIR, exist_ok=True)

def download_sms_spam():
    print("\n--- Downloading SMS Spam Collection ---")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = os.path.join(RAW_DATA_DIR, "smsspamcollection.zip")
    extract_path = os.path.join(RAW_DATA_DIR, "sms_spam")
    
    if not os.path.exists(os.path.join(extract_path, "SMSSpamCollection")):
        os.makedirs(extract_path, exist_ok=True)
        print("Downloading from UCI...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        os.remove(zip_path)
        print(f"[DONE] Downloaded to {extract_path}")
    else:
        print("[DONE] SMS Spam Collection already exists.")

def download_phiusiil():
    print("\n--- Downloading PhiUSIIL URL Dataset ---")
    dest_file = os.path.join(RAW_DATA_DIR, "PhiUSIIL_Phishing_URL_Dataset.csv")
    if not os.path.exists(dest_file):
        try:
            print("Fetching from ucimlrepo (ID: 967)... This may take a minute.")
            dataset = fetch_ucirepo(id=967)
            X = dataset.data.features
            y = dataset.data.targets
            df = pd.concat([X, y], axis=1)
            df.to_csv(dest_file, index=False)
            print(f"[DONE] Saved to {dest_file}")
        except Exception as e:
            print(f"[ERROR] Failed to fetch PhiUSIIL from ucimlrepo: {e}")
    else:
        print("[DONE] PhiUSIIL URL Dataset already exists.")

def download_phishing_emails():
    print("\n--- Downloading Phishing Email Dataset (Compilation) ---")
    dest_file = os.path.join(RAW_DATA_DIR, "Phishing_Email.csv")
    if not os.path.exists(dest_file):
        try:
            print("Downloading via Kagglehub...")
            import shutil
            import kagglehub
            path = kagglehub.dataset_download("naserabdullahalam/phishing-email-dataset")
            for file in os.listdir(path):
                if file.endswith('.csv'):
                    shutil.copy(os.path.join(path, file), dest_file)
            print(f"[DONE] Copied to {dest_file}")
        except Exception as e:
            print(f"[ERROR] Kaggle API failed: {e}")
            print("Please ensure kaggle.json is in C:\\Users\\offic\\.kaggle\\kaggle.json")
    else:
        print("[DONE] Phishing Email Dataset already exists.")

if __name__ == "__main__":
    download_sms_spam()
    download_phiusiil()
    download_phishing_emails()
    print("\n[SUCCESS] Setup script finished!")
