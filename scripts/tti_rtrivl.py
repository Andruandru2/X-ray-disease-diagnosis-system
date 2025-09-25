# step5_6_retrieval.py
# 🔹 Image→Text & Text→Image Retrieval with trained DNN models
import os
import random
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import pandas as pd
from torchvision import transforms

# -------- Paths --------
CSV_PATH = "E:/foordeliver/aids/Project/medic/data/cxr_dataset_cleaned.csv"
IMG_DIR = "E:/foordeliver/aids/Project/medic/data/images"
TOP_K = 3

# -------- Load features --------
image_features = np.load("image_features.npy")
text_features = np.load("text_features.npy")

# -------- Model --------
class FeatureMapper(nn.Module):
    def __init__(self, input_dim, output_dim=256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
    def forward(self, x):
        return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img_model = FeatureMapper(input_dim=1024, output_dim=256).to(device)
txt_model = FeatureMapper(input_dim=768, output_dim=256).to(device)

img_model.load_state_dict(torch.load("image_mapper_contrastive_v2.pth", map_location=device))
txt_model.load_state_dict(torch.load("text_mapper_contrastive_v2.pth", map_location=device))

img_model.eval()
txt_model.eval()

# -------- Similarity --------
def cosine_sim(a, b):
    return torch.nn.functional.cosine_similarity(a, b)

def retrieve_text_for_image(image_feat):
    with torch.no_grad():
        q_img = torch.tensor(image_feat, dtype=torch.float32).unsqueeze(0).to(device)
        q_img_emb = img_model(q_img)
        q_img_emb = nn.functional.normalize(q_img_emb, dim=1)

        txt_feats_tensor = torch.tensor(text_features, dtype=torch.float32).to(device)
        txt_embs = txt_model(txt_feats_tensor)
        txt_embs = nn.functional.normalize(txt_embs, dim=1)

        sims = cosine_sim(q_img_emb, txt_embs)
        top_indices = sims.topk(TOP_K).indices.cpu().numpy()
    return top_indices, sims.cpu().numpy()

def retrieve_image_for_text(text_feat):
    with torch.no_grad():
        q_txt = torch.tensor(text_feat, dtype=torch.float32).unsqueeze(0).to(device)
        q_txt_emb = txt_model(q_txt)
        q_txt_emb = nn.functional.normalize(q_txt_emb, dim=1)

        img_feats_tensor = torch.tensor(image_features, dtype=torch.float32).to(device)
        img_embs = img_model(img_feats_tensor)
        img_embs = nn.functional.normalize(img_embs, dim=1)

        sims = cosine_sim(q_txt_emb, img_embs)
        top_indices = sims.topk(TOP_K).indices.cpu().numpy()
    return top_indices, sims.cpu().numpy()

# -------- Dataset --------
df = pd.read_csv(CSV_PATH)

# -------- Random Image->Text Test --------
rand_idx = random.randint(0, len(df) - 1)
rand_img_path = os.path.join(IMG_DIR, os.path.basename(df.iloc[rand_idx]["image_path"]))
rand_text = df.iloc[rand_idx]["cleaned_report"]

print(f"🖼 Random Test Image: {rand_img_path}")
print("\n🔍 Retrieving top matching reports...")

top_idxs, scores = retrieve_text_for_image(image_features[rand_idx])
for rank, idx in enumerate(top_idxs, start=1):
    print(f"Rank {rank} (Score: {scores[idx]:.4f}): {df.iloc[idx]['cleaned_report']}")

# -------- Random Text->Image Test --------
rand_idx = random.randint(0, len(df) - 1)
rand_text_feat = text_features[rand_idx]

print(f"\n📝 Query report: {df.iloc[rand_idx]['cleaned_report']}")
print("\n📂 Top matching images:")

top_idxs, scores = retrieve_image_for_text(rand_text_feat)
for rank, idx in enumerate(top_idxs, start=1):
    print(f"Rank {rank} (Score: {scores[idx]:.4f}): {df.iloc[idx]['image_path']}")
