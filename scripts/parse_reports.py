# prepare_summarization_pairs.py  step 2
'''import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# -------- CONFIG --------
CSV_IN = "E:/foordeliver/aids/Project/medic/data/cxr_dataset.csv"         # input from previous step
OUT_DIR = "summarization_data"     # output folder
MIN_TARGET_WORDS = 3              # drop pairs with extremely short impressions
TEST_SIZE = 0.10
VAL_SIZE = 0.10
RANDOM_STATE = 42

# Optional: provide a JSON file mapping image_path -> "label1; label2"
# e.g. {"E:/.../CXR_1_IM-0001-3001.png": "pneumonia; effusion", ...}
IMAGE_LABEL_MAP = None  # set to None if you don't have it

# ------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(CSV_IN)
print(f"Loaded {len(df)} rows from {CSV_IN}")

# Ensure necessary columns exist
# You told me earlier you have 'findings' and 'impression' and combined 'report_text'
if "report_text" not in df.columns:
    # create it from findings + impression if missing
    df["report_text"] = df.get("findings", "").fillna("") + " " + df.get("impression", "").fillna("")

# Drop rows with missing report_text or impression
df = df.dropna(subset=["report_text", "impression"])
print(f"After dropping rows with missing report/impression: {len(df)} rows remain")

# Load optional image label map
image_label_map = {}
if IMAGE_LABEL_MAP and os.path.exists(IMAGE_LABEL_MAP):
    with open(IMAGE_LABEL_MAP, "r", encoding="utf-8") as f:
        image_label_map = json.load(f)
    print(f"Loaded image label map with {len(image_label_map)} entries")
else:
    print("No image label map found or not provided -> continuing without image labels")

# Simple text cleanup function for summarization input (keep punctuation; strip excess spaces)
def clean_text_for_summarization(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = " ".join(text.split())  # collapse multiple spaces/newlines
    return text

pairs = []
missing_image_labels = 0

for _, row in tqdm(df.iterrows(), total=len(df)):
    image_path = row.get("image_path", "")
    report_text = clean_text_for_summarization(row.get("report_text", ""))
    target_text = clean_text_for_summarization(row.get("impression", ""))

    # skip extremely short targets
    if len(target_text.split()) < MIN_TARGET_WORDS:
        continue

    # Optionally prepend image labels
    prefix = ""
    if image_label_map:
        lbl = image_label_map.get(image_path) or image_label_map.get(os.path.basename(image_path))
        if lbl:
            prefix = f"Image labels: {lbl}. "
        else:
            missing_image_labels += 1

    input_text = prefix + "Report: " + report_text
    pairs.append({"input_text": input_text, "target_text": target_text, "image_path": image_path})

print(f"Prepared {len(pairs)} pairs (skipped short targets). Missing image labels: {missing_image_labels}")

# Convert to DataFrame
pairs_df = pd.DataFrame(pairs)

# Shuffle + split
train_val, test_df = train_test_split(pairs_df, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
relative_val = VAL_SIZE / (1 - TEST_SIZE)  # adjust val relative to remaining after test split
train_df, val_df = train_test_split(train_val, test_size=relative_val, random_state=RANDOM_STATE, shuffle=True)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Save CSV with everything
pairs_df.to_csv(os.path.join(OUT_DIR, "summ_pairs_all.csv"), index=False)
train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

# Also save JSONL for Hugging Face / Trainer convenience
def save_jsonl(df_in, path):
    with open(path, "w", encoding="utf-8") as out:
        for _, r in df_in.iterrows():
            obj = {"input_text": r["input_text"], "target_text": r["target_text"]}
            out.write(json.dumps(obj, ensure_ascii=False) + "\n")

save_jsonl(train_df, os.path.join(OUT_DIR, "train.jsonl"))
save_jsonl(val_df, os.path.join(OUT_DIR, "val.jsonl"))
save_jsonl(test_df, os.path.join(OUT_DIR, "test.jsonl"))

print("Saved CSV and JSONL files to", OUT_DIR)'''




import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# -------- CONFIG --------
CSV_IN = "E:/foordeliver/aids/Project/medic/data/cxr_dataset.csv"
OUT_DIR = "summarization_data"
MIN_TARGET_WORDS = 2     # allow short impressions like "normal study"
TEST_SIZE = 0.10
VAL_SIZE = 0.10
RANDOM_STATE = 42
IMAGE_LABEL_MAP = None   # optional JSON with image labels

# ------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(CSV_IN)
print(f"Loaded {len(df)} rows from {CSV_IN}")

# Ensure 'report_text'
if "report_text" not in df.columns:
    df["report_text"] = df["findings"].fillna("") + " " + df["impression"].fillna("")

# Drop rows with missing impression only (target must exist)
df = df.dropna(subset=["impression"])
print(f"After dropping rows with missing impression: {len(df)} rows remain")

# Load optional label map
image_label_map = {}
if IMAGE_LABEL_MAP and os.path.exists(IMAGE_LABEL_MAP):
    with open(IMAGE_LABEL_MAP, "r", encoding="utf-8") as f:
        image_label_map = json.load(f)
    print(f"Loaded image label map with {len(image_label_map)} entries")
else:
    print("No image label map provided")

# Clean function
def clean_text_for_summarization(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.strip().split())

pairs = []
missing_image_labels = 0

for row in tqdm(df.itertuples(index=False), total=len(df)):
    image_path = getattr(row, "image_path", "")
    report_text = clean_text_for_summarization(getattr(row, "report_text", ""))
    target_text = clean_text_for_summarization(getattr(row, "impression", ""))

    if len(target_text.split()) < MIN_TARGET_WORDS:
        continue

    prefix = ""
    if image_label_map:
        lbl = image_label_map.get(image_path) or image_label_map.get(os.path.basename(image_path))
        if lbl:
            prefix = f"Image labels: {lbl}. "
        else:
            missing_image_labels += 1

    input_text = prefix + "Report: " + report_text
    pairs.append({"input_text": input_text, "target_text": target_text, "image_path": image_path})

print(f"Prepared {len(pairs)} pairs (skipped short targets). Missing image labels: {missing_image_labels}")

pairs_df = pd.DataFrame(pairs)

# Shuffle + split
train_val, test_df = train_test_split(pairs_df, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
relative_val = VAL_SIZE / (1 - TEST_SIZE)
train_df, val_df = train_test_split(train_val, test_size=relative_val, random_state=RANDOM_STATE, shuffle=True)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Save CSVs
pairs_df.to_csv(os.path.join(OUT_DIR, "summ_pairs_all.csv"), index=False)
train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

# Save JSONLs
def save_jsonl(df_in, path):
    with open(path, "w", encoding="utf-8") as out:
        for _, r in df_in.iterrows():
            out.write(json.dumps({"input_text": r["input_text"], "target_text": r["target_text"]}, ensure_ascii=False) + "\n")

save_jsonl(train_df, os.path.join(OUT_DIR, "train.jsonl"))
save_jsonl(val_df, os.path.join(OUT_DIR, "val.jsonl"))
save_jsonl(test_df, os.path.join(OUT_DIR, "test.jsonl"))

print("✅ Saved CSV and JSONL files to", OUT_DIR)

