import os# step 4
import cv2
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split

# Paths
csv_path = "cxr_dataset.csv"

# Load CSV
df = pd.read_csv(csv_path)

# Drop rows with missing reports
df = df.dropna(subset=["findings", "impression"])

# Combine findings and impression into one text field
df["report_text"] = df["findings"].fillna("") + " " + df["impression"].fillna("")

# Text cleaning function
def clean_text(text):
    text = text.lower()                      # lowercase
    text = re.sub(r"[^a-z0-9\s]", "", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip() # remove extra spaces
    return text

df["report_text"] = df["report_text"].apply(clean_text)

# Image preprocessing function
IMG_SIZE = 224

def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # medical images are often grayscale
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0  # normalize
    img = np.expand_dims(img, axis=-1)  # (224, 224, 1)
    return img

# Preprocess images and filter out missing ones
images = []
texts = []
for idx, row in df.iterrows():
    img = preprocess_image(row["image_path"])
    if img is not None:
        images.append(img)
        texts.append(row["report_text"])

images = np.array(images)
texts = np.array(texts)

# Train-test split
X_train_img, X_test_img, X_train_text, X_test_text = train_test_split(
    images, texts, test_size=0.2, random_state=42
)

# Save preprocessed arrays
np.save("X_train_img.npy", X_train_img)
np.save("X_test_img.npy", X_test_img)
np.save("X_train_text.npy", X_train_text)
np.save("X_test_text.npy", X_test_text)

print(f"✅ Preprocessing complete: {images.shape[0]} samples ready for training")
