# Step 8: Image-to-Text Retrieval (Improved Version)
# ====== Image-to-Text Retrieval using CNN-RNN (Checkpoint-Compatible) ======
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import random
from PIL import Image
import torchvision.transforms as transforms
from sklearn.metrics.pairwise import cosine_similarity

# ====== 1. Define CNN-RNN model (checkpoint compatible) ======
class CNNRNNModel(nn.Module):
    def __init__(self):
        super(CNNRNNModel, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),  # 1-channel grayscale
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64*8*8, 256),  # matches checkpoint
            nn.ReLU()
        )
        self.text_fc = nn.Linear(768, 128)
        self.lstm = nn.LSTM(128, 256, batch_first=True)
        self.combine_fc = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, img, txt):
        img_feat = self.cnn(img)
        txt_feat = self.text_fc(txt).unsqueeze(1)
        _, (h_n, _) = self.lstm(txt_feat)
        lstm_out = h_n.squeeze(0)
        combined = torch.cat([img_feat, lstm_out], dim=1)
        output = self.combine_fc(combined)
        return output, img_feat, lstm_out  # Return embeddings for retrieval

# ====== 2. Device setup and model loading ======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNRNNModel().to(device)
model.load_state_dict(torch.load("cnn_rnn_model.pth", map_location=device))
model.eval()

# ====== 3. Load dataset ======
df = pd.read_csv("E:/foordeliver/aids/Project/medic/data/cxr_dataset_cleaned.csv")
df["image_path"] = df["image_path"].apply(lambda x: os.path.normpath(x.strip()))

# ====== 4. Image preprocessing (grayscale + 32x32) ======
transform = transforms.Compose([
    transforms.Resize((32, 32)),  # small image to match CNN
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def preprocess_image(image_path):
    img = Image.open(image_path).convert('L')  # grayscale
    img_t = transform(img).unsqueeze(0).to(device)
    return img_t

def preprocess_text(txt_feat):
    txt_tensor = torch.tensor(txt_feat, dtype=torch.float32).unsqueeze(0).to(device)
    return txt_tensor

# ====== 5. Precompute text embeddings ======
print("📝 Precomputing text embeddings...")
text_features = np.load("text_features.npy")  # Shape (N, 768)
text_embeddings = []

with torch.no_grad():
    for txt_feat in text_features:
        txt_tensor = preprocess_text(txt_feat)
        _, _, txt_embed = model(torch.zeros((1,1,32,32), device=device), txt_tensor)
        text_embeddings.append(txt_embed.cpu().numpy())

text_embeddings = np.vstack(text_embeddings)
print(f"✅ Text embeddings shape: {text_embeddings.shape}")

# ====== Retrieval function with normalized embeddings ======
from sklearn.preprocessing import normalize

# Normalize text embeddings once after precomputing
text_embeddings = normalize(text_embeddings, axis=1)

def retrieve_top_reports(query_image_path, top_k=3):
    query_img = preprocess_image(query_image_path)

    with torch.no_grad():
        _, img_embed, _ = model(query_img, torch.zeros((1,768), device=device))
        query_embed = img_embed.cpu().numpy()
        query_embed = query_embed / np.linalg.norm(query_embed)  # normalize query

    # Cosine similarity
    sims = cosine_similarity(query_embed, text_embeddings)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]

    print(f"\n🔍 Query Image: {query_image_path}")

    try:
        gt_report = df[df["image_path"] == query_image_path]["cleaned_report"].values[0]
        print(f"\n📄 Ground Truth Report:\n{gt_report}")
    except IndexError:
        print("\n⚠ Ground truth report not found in dataset.")

    print("\n📑 Top Retrieved Reports:")
    for rank, idx in enumerate(top_indices, start=1):
        print(f"\nRank {rank} (Score: {sims[idx]:.4f}):")
        print(df.iloc[idx]["cleaned_report"])


# ====== 7. Test random images ======
def test_random_images(num_tests=5, top_k=3):
    test_images = random.sample(list(df["image_path"]), num_tests)
    for img_path in test_images:
        retrieve_top_reports(img_path, top_k=top_k)

# ====== 8. Run tests ======
if __name__ == "__main__":
    test_random_images(num_tests=5, top_k=3)
