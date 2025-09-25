# Step 7: Retrieval Evaluation
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ====== 1. Define same Mapper model ======
class Mapper(nn.Module):
    def __init__(self, input_dim, output_dim=256):
        super(Mapper, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
    def forward(self, x):
        return self.fc(x)

# ====== 2. Load trained models ======
image_mapper = Mapper(input_dim=1024)
text_mapper = Mapper(input_dim=768)

image_mapper.load_state_dict(torch.load("image_mapper.pth"))
text_mapper.load_state_dict(torch.load("text_mapper.pth"))

image_mapper.eval()
text_mapper.eval()

# ====== 3. Load features ======
image_features = np.load("image_features.npy")  # Shape: (N, 1024)
text_features = np.load("text_features.npy")    # Shape: (N, 768)

# ====== 4. Map to shared space ======
with torch.no_grad():
    img_embeds = image_mapper(torch.tensor(image_features, dtype=torch.float32)).numpy()
    txt_embeds = text_mapper(torch.tensor(text_features, dtype=torch.float32)).numpy()

# ====== 5. Evaluation functions ======
def recall_at_k(sim_matrix, k):
    correct = 0
    for i in range(sim_matrix.shape[0]):
        top_k = np.argsort(sim_matrix[i])[::-1][:k]
        if i in top_k:
            correct += 1
    return correct / sim_matrix.shape[0]

def mean_reciprocal_rank(sim_matrix):
    rr_total = 0
    for i in range(sim_matrix.shape[0]):
        ranking = np.argsort(sim_matrix[i])[::-1]
        rank_pos = np.where(ranking == i)[0][0] + 1
        rr_total += 1 / rank_pos
    return rr_total / sim_matrix.shape[0]

# ====== 6. Compute similarities ======
sim_img_to_txt = cosine_similarity(img_embeds, txt_embeds)
sim_txt_to_img = cosine_similarity(txt_embeds, img_embeds)

# ====== 7. Metrics ======
for name, sim in [("Image→Text", sim_img_to_txt), ("Text→Image", sim_txt_to_img)]:
    r1 = recall_at_k(sim, 1)
    r5 = recall_at_k(sim, 5)
    mrr = mean_reciprocal_rank(sim)
    print(f"\n📊 {name} Retrieval Metrics:")
    print(f"Recall@1: {r1:.4f}")
    print(f"Recall@5: {r5:.4f}")
    print(f"MRR: {mrr:.4f}")
