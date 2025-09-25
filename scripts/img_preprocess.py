# step 3
'''import pydicom#step 3
import cv2
import numpy as np
import os
from tqdm import tqdm

# Example paths
dicom_dir = "E:/foordeliver/aids/Project/medic/data/images"
output_dir = "E:/foordeliver/aids/Project/medic/data/processed_images"
os.makedirs(output_dir, exist_ok=True)

IMG_SIZE = 224

def preprocess_xray(dicom_path, output_path):
    # Load DICOM file
    dicom_data = pydicom.dcmread(dicom_path)
    img = dicom_data.pixel_array.astype(np.float32)
    
    # Normalize pixel values
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    
    # Convert to 3-channel (CNNs expect RGB)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Save as PNG
    cv2.imwrite(output_path, img)

# Batch process all images
for file in tqdm(os.listdir(dicom_dir)):
    if file.endswith(".dcm"):
        preprocess_xray(
            os.path.join(dicom_dir, file),
            os.path.join(output_dir, file.replace(".dcm", ".png"))
        )
'''



# img_preprocessing.py  (Step 3 - Improved)
import pydicom
import cv2
import numpy as np
import os
from tqdm import tqdm

# Paths
dicom_dir = "E:/foordeliver/aids/Project/medic/data/images"
output_dir = "E:/foordeliver/aids/Project/medic/data/processed_images"
os.makedirs(output_dir, exist_ok=True)

IMG_SIZE = 224  # CNN input size

def preprocess_xray(dicom_path, output_path, apply_hist_eq=True):
    try:
        # Load DICOM file
        dicom_data = pydicom.dcmread(dicom_path)
        img = dicom_data.pixel_array.astype(np.float32)

        # Normalize pixel values (0–255)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = img.astype(np.uint8)

        # Optional: Histogram Equalization (contrast enhancement)
        if apply_hist_eq:
            img = cv2.equalizeHist(img)

        # Convert to 3-channel (CNN expects RGB)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Resize to standard size
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        # Save as PNG (0–255 pixel values)
        cv2.imwrite(output_path, img)

    except Exception as e:
        print(f"❌ Skipping {dicom_path}, error: {e}")

# Batch process all .dcm images
print(f"📂 Processing DICOMs from: {dicom_dir}")
for file in tqdm(os.listdir(dicom_dir), desc="Converting DICOM to PNG"):
    if file.lower().endswith(".dcm"):
        dicom_path = os.path.join(dicom_dir, file)
        output_path = os.path.join(output_dir, file.replace(".dcm", ".png"))
        preprocess_xray(dicom_path, output_path)

print(f"✅ Finished processing. PNGs saved in: {output_dir}")
