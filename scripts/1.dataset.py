import os
import re
import xml.etree.ElementTree as ET
import pandas as pd

# ---------------- CONFIG ----------------
images_path = "E:/foordeliver/aids/Project/medic/data/images"
reports_path = "E:/foordeliver/aids/Project/medic/data/reports/ecgen-radiology"
output_csv = "cxr_dataset.csv"

# Define disease keywords (add more if needed)
disease_keywords = {
    "Pneumonia": ["pneumonia", "infiltrate", "consolidation"],
    "Edema": ["edema", "fluid", "pulmonary edema"],
    "Atelectasis": ["atelectasis", "collapse"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart"],
    "No Finding": ["no finding", "normal", "clear lungs"]
}

# Function to classify disease from text
def classify_disease(text):
    text_lower = text.lower()
    for disease, keywords in disease_keywords.items():
        for kw in keywords:
            if kw in text_lower:
                return disease
    return "Unknown"

# ---------------- PROCESS DATASET ----------------
data = []
all_images = os.listdir(images_path)

for report_file in os.listdir(reports_path):
    if not report_file.endswith(".xml"):
        continue

    report_id = report_file.replace(".xml", "")
    report_full_path = os.path.join(reports_path, report_file)

    # Match image filename
    pattern = re.compile(rf"CXR{report_id}[_\.]")
    matching_images = [img for img in all_images if pattern.search(img)]
    if not matching_images:
        continue

    image_filename = matching_images[0]
    image_full_path = os.path.join(images_path, image_filename)

    # Parse XML report
    try:
        tree = ET.parse(report_full_path)
        root = tree.getroot()
        findings = (root.findtext(".//AbstractText[@Label='FINDINGS']") or "").strip()
        impression = (root.findtext(".//AbstractText[@Label='IMPRESSION']") or "").strip()
    except Exception as e:
        print(f"⚠️ Error parsing {report_file}: {e}")
        continue

    combined_text = f"{findings} {impression}".strip()
    disease = classify_disease(combined_text)

    data.append({
        "report_id": report_id,
        "image_path": image_full_path,
        "filename": image_filename,
        "findings": findings,
        "impression": impression,
        "combined_text": combined_text,
        "disease": disease
    })

# Save CSV
df = pd.DataFrame(data)
df.to_csv(output_csv, index=False)

print(f"✅ Processed {len(df)} image–report pairs")
print(f"📄 Saved to {output_csv}")
print(df['disease'].value_counts())
