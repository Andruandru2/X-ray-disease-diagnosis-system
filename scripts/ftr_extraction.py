import os        #step 6
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# =========================
# Step 1 – Image Feature Extraction Setup
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

densenet = models.densenet121(pretrained=True)
densenet.classifier = torch.nn.Identity()  # Remove classification layer
densenet.eval()

def extract_image_features(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        img_t = transform(img).unsqueeze(0)
        with torch.no_grad():
            features = densenet(img_t)
        return features.squeeze().numpy()
    except Exception as e:
        print(f"❌ Error processing image {image_path}: {e}")
        return None

# =========================
# Step 2 – Text Feature Extraction Setup
# =========================
tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
text_model = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
text_model.eval()

def extract_text_features(report_text):
    try:
        inputs = tokenizer(report_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = text_model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # CLS token embedding
        return cls_embedding.squeeze().numpy()
    except Exception as e:
        print(f"❌ Error processing text: {e}")
        return None

# =========================
# Step 3 – Load Dataset and Process
# =========================
csv_path = "E:/foordeliver/aids/Project/medic/data/cxr_dataset_cleaned.csv"  # Update path if needed
image_base_path = "E:/foordeliver/aids/Project/medic/data/images"  # Folder where all images are stored

df = pd.read_csv(csv_path)

image_features = []
text_features = []

print("🚀 Extracting features...")
for _, row in tqdm(df.iterrows(), total=len(df)):
    image_path = os.path.join(image_base_path, row["image_path"])  # Adjust if CSV column name is different
    report_text = str(row["report_text"]) if "report_text" in row else ""

    img_feat = extract_image_features(image_path)
    txt_feat = extract_text_features(report_text)

    if img_feat is not None and txt_feat is not None:
        image_features.append(img_feat)
        text_features.append(txt_feat)

# =========================
# Step 4 – Save Arrays
# =========================
image_feature_array = np.array(image_features)
text_feature_array = np.array(text_features)

np.save("image_features.npy", image_feature_array)
np.save("text_features.npy", text_feature_array)

print(f"✅ Saved image features: {image_feature_array.shape}")
print(f"✅ Saved text features: {text_feature_array.shape}")
