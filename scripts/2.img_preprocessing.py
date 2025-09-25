import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
# Load dataset from Phase 1
df = pd.read_csv("cxr_dataset.csv")

# Optional: Remove 'Unknown' class if you don't want it
df = df[df['disease'] != 'Unknown'].reset_index(drop=True)

print(df['disease'].value_counts())
def preprocess_image(img_path, target_size=(224,224)):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # grayscale
    if img is None:
        return None
    img = cv2.resize(img, target_size)               # resize
    img = img / 255.0                                # normalize
    img = np.expand_dims(img, axis=-1)              # add channel for CNN
    return img
X = []
y = []

for idx, row in df.iterrows():
    img = preprocess_image(row['image_path'])
    if img is not None:
        X.append(img)
        y.append(row['disease'])

X = np.array(X)
print("Image data shape:", X.shape)

# Encode labels to integers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print("Label mapping:", dict(zip(label_encoder.classes_, range(len(label_encoder.classes_)))))

# One-hot encode labels
y_onehot = to_categorical(y_encoded)
print("One-hot labels shape:", y_onehot.shape)
X_train, X_val, y_train, y_val = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42, stratify=y_onehot
)

print("Training samples:", X_train.shape[0])
print("Validation samples:", X_val.shape[0])
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_encoded),
    y=y_encoded
)

class_weights_dict = dict(enumerate(class_weights))
print("Class weights:", class_weights_dict)


import numpy as np

# Save on your laptop first
np.save("X_train.npy", X_train)
np.save("X_val.npy", X_val)
np.save("y_train.npy", y_train)
np.save("y_val.npy", y_val)
import pickle

# Save on laptop
with open("class_weights.pkl", "wb") as f:
    pickle.dump(class_weights_dict, f)
print(X_train.shape)
if len(X_train.shape) == 3:
    X_train = np.expand_dims(X_train, axis=-1)
