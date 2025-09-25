import pandas as pd
import nltk
import re

nltk.download('punkt')

def clean_report(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    return text.strip()

# Load our dataset
reports_df = pd.read_csv("E:/foordeliver/aids/Project/medic/data/cxr_dataset.csv")

# Combine findings + impression into one column
reports_df["report"] = (
    reports_df["findings"].fillna("") + " " + reports_df["impression"].fillna("")
)

# Clean the combined report text
reports_df['cleaned_report'] = reports_df['report'].apply(clean_report)

# Save processed text dataset
reports_df.to_csv("E:/foordeliver/aids/Project/medic/data/cxr_dataset_cleaned.csv", index=False)

print("✅ Text preprocessing complete:", len(reports_df), "records saved.")
