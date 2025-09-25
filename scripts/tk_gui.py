import os
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import pandas as pd
from torchvision import models, transforms

# --- Paths and constants ---
CSV_PATH = "E:/foordeliver/aids/Project/medic/data/cxr_dataset_cleaned.csv"
IMAGE_FEATURES_PATH = "image_features.npy"
TEXT_FEATURES_PATH = "text_features.npy"
IMAGE_MAPPER_PATH = "image_mapper.pth"
TEXT_MAPPER_PATH = "text_mapper.pth"
TOP_K = 3

# --- Load dataset and features ---
df = pd.read_csv(CSV_PATH)
image_features = np.load(IMAGE_FEATURES_PATH)
text_features = np.load(TEXT_FEATURES_PATH)

# --- Device setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Feature Mapper model class ---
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

# --- Load trained models ---
img_model = FeatureMapper(input_dim=1024).to(device)
txt_model = FeatureMapper(input_dim=768).to(device)
img_model.load_state_dict(torch.load(IMAGE_MAPPER_PATH, map_location=device))
txt_model.load_state_dict(torch.load(TEXT_MAPPER_PATH, map_location=device))
img_model.eval()
txt_model.eval()

# --- Image transform for DenseNet ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --- DenseNet feature extractor ---
densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
densenet.classifier = nn.Identity()
densenet.eval().to(device)

def extract_image_features(image_path):
    img = Image.open(image_path).convert('RGB')
    img_t = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        features = densenet(img_t)
    return features.squeeze().cpu().numpy()

def retrieve_top_reports(image_feat, top_k=TOP_K):
    with torch.no_grad():
        q_img = torch.tensor(image_feat, dtype=torch.float32).unsqueeze(0).to(device)
        q_img_emb = img_model(q_img)
        q_img_emb = nn.functional.normalize(q_img_emb, dim=1)

        txt_feats_tensor = torch.tensor(text_features, dtype=torch.float32).to(device)
        txt_embs = txt_model(txt_feats_tensor)
        txt_embs = nn.functional.normalize(txt_embs, dim=1)

        sims = torch.nn.functional.cosine_similarity(q_img_emb, txt_embs)
        top_indices = sims.topk(top_k).indices.cpu().numpy()
        top_scores = sims.topk(top_k).values.cpu().numpy()

    reports = []
    for idx, score in zip(top_indices, top_scores):
        report = df.iloc[idx]["cleaned_report"]
        reports.append((report, score))
    return reports

# --- Tkinter GUI ---
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("X-ray Image to Medical Report Retrieval")
        self.geometry("700x500")

        self.label = tk.Label(self, text="Upload an X-ray image to get matching medical reports")
        self.label.pack(pady=10)

        self.upload_btn = tk.Button(self, text="Upload Image", command=self.upload_image)
        self.upload_btn.pack()

        self.report_box = scrolledtext.ScrolledText(self, width=80, height=25)
        self.report_box.pack(pady=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")]
        )
        if not file_path:
            return

        self.report_box.delete(1.0, tk.END)
        self.report_box.insert(tk.END, "Processing image and retrieving reports...\n")
        self.update()

        try:
            image_feat = extract_image_features(file_path)
            reports = retrieve_top_reports(image_feat)

            self.report_box.delete(1.0, tk.END)
            self.report_box.insert(tk.END, f"X-ray Image: {os.path.basename(file_path)}\n\n")
            for i, (report, score) in enumerate(reports, 1):
                self.report_box.insert(tk.END, f"Rank {i} (Similarity Score: {score:.4f}):\n{report}\n\n")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process image:\n{str(e)}")

if __name__ == "__main__":
    app = App()
    app.mainloop()
