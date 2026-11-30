import os
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')

def explore():
    print("=== 1. SMS Spam Collection ===")
    sms_path = os.path.join(RAW_DATA_DIR, "sms_spam", "SMSSpamCollection")
    if os.path.exists(sms_path):
        sms_df = pd.read_csv(sms_path, sep='\t', names=['label', 'message'])
        print(f"Shape: {sms_df.shape}")
        print("Columns:", sms_df.columns.tolist())
        print(sms_df.head(2).to_string(index=False))
        print("--- Label Distribution ---")
        print(sms_df['label'].value_counts())
    else:
        print("Not found.")
    
    print("\n" + "="*40)
    print("=== 2. PhiUSIIL Phishing URL Dataset ===")
    url_path = os.path.join(RAW_DATA_DIR, "PhiUSIIL_Phishing_URL_Dataset.csv")
    if os.path.exists(url_path):
        url_df = pd.read_csv(url_path)
        print(f"Shape: {url_df.shape}")
        print("Columns (First 15):", url_df.columns.tolist()[:15])
        print("--- Label Distribution (0=Legit, 1=Phishing) ---")
        label_col = 'label' if 'label' in url_df.columns else url_df.columns[-1]
        print(url_df[label_col].value_counts())
    else:
        print("Not found.")
        
    print("\n" + "="*40)
    print("=== 3. Phishing Email Dataset ===")
    email_path = os.path.join(RAW_DATA_DIR, "Phishing_Email.csv")
    if os.path.exists(email_path):
        try:
            email_df = pd.read_csv(email_path)
            print(f"Shape: {email_df.shape}")
            print("Columns:", email_df.columns.tolist())
            print("--- Label Distribution ---")
            label_col = 'Email Type' if 'Email Type' in email_df.columns else email_df.columns[-1]
            print(email_df[label_col].value_counts())
        except Exception as e:
            print("Error reading email dataset:", e)
    else:
        print("Not found.")

if __name__ == "__main__":
    explore()
