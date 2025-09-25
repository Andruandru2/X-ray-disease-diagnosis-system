# Step 7: Train DNN-based retrieval model for image-text matching (Contrastive Loss)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

# --------- 1. Load features (no pre-normalization) ----------
image_features = np.load("image_features.npy")  # (N, 1024)
text_features = np.load("text_features.npy")    # (N, 768)

# --------- 2. Dataset with negative sampling ----------
class ImageTextDataset(Dataset):
    def __init__(self, img_feats, txt_feats):
        self.img_feats = torch.tensor(img_feats, dtype=torch.float32)
        self.txt_feats = torch.tensor(txt_feats, dtype=torch.float32)

    def __len__(self):
        return len(self.img_feats)

    def __getitem__(self, idx):
        return self.img_feats[idx], self.txt_feats[idx]

dataset = ImageTextDataset(image_features, text_features)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True, drop_last=True)

# --------- 3. Feature Mapper Model ----------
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

img_model = FeatureMapper(input_dim=1024, output_dim=256)
txt_model = FeatureMapper(input_dim=768, output_dim=256)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
img_model.to(device)
txt_model.to(device)

# --------- 4. InfoNCE Loss (Contrastive) ----------
# Temperature scaling for sharper softmax
temperature = 0.07

def info_nce_loss(img_emb, txt_emb, temp=temperature):
    # Normalize embeddings
    img_emb = nn.functional.normalize(img_emb, dim=1)
    txt_emb = nn.functional.normalize(txt_emb, dim=1)

    # Compute similarity matrix
    logits = torch.matmul(img_emb, txt_emb.t()) / temp

    batch_size = img_emb.size(0)
    labels = torch.arange(batch_size).to(device)

    loss_i2t = nn.CrossEntropyLoss()(logits, labels)  # image to text
    loss_t2i = nn.CrossEntropyLoss()(logits.t(), labels)  # text to image

    return (loss_i2t + loss_t2i) / 2

# --------- 5. Optimizer ----------
optimizer = optim.Adam(list(img_model.parameters()) + list(txt_model.parameters()), lr=5e-4)

# --------- 6. Training loop ----------
epochs = 50
for epoch in range(epochs):
    img_model.train()
    txt_model.train()
    total_loss = 0

    for img_feats, txt_feats in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
        img_feats = img_feats.to(device)
        txt_feats = txt_feats.to(device)

        img_emb = img_model(img_feats)
        txt_emb = txt_model(txt_feats)

        loss = info_nce_loss(img_emb, txt_emb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss / len(dataloader):.4f}")

# --------- 7. Save models ----------
torch.save(img_model.state_dict(), "image_mapper_contrastive_v2.pth")
torch.save(txt_model.state_dict(), "text_mapper_contrastive_v2.pth")
print("✅ Models saved successfully!")
