'''import os          #step 1
import xml.etree.ElementTree as ET
import pandas as pd

# Paths
images_path = "E:/foordeliver/aids/Project/medic/data/images"
reports_path = "E:/foordeliver/aids/Project/medic/data/reports/ecgen-radiology"

data = []

# Loop through all XML report files
for report_file in os.listdir(reports_path):
    if report_file.endswith(".xml"):
        report_id = report_file.replace(".xml", "")  # e.g., "1"
        report_full_path = os.path.join(reports_path, report_file)

        # Find matching image
        matching_images = [img for img in os.listdir(images_path) if img.startswith(f"CXR{report_id}_")]
        if not matching_images:
            continue  # No match found

        image_filename = matching_images[0]  # Take the first match
        image_full_path = os.path.join(images_path, image_filename)

        # Parse XML
        tree = ET.parse(report_full_path)
        root = tree.getroot()
        findings = root.findtext(".//AbstractText[@Label='FINDINGS']")
        impression = root.findtext(".//AbstractText[@Label='IMPRESSION']")

        data.append({
            "image_path": image_full_path,
            "findings": findings if findings else "",
            "impression": impression if impression else ""
        })

# Save
df = pd.DataFrame(data)
df.to_csv("cxr_dataset.csv", index=False)

print(f"✅ Processed {len(df)} image–report pairs")
print("📄 Saved to cxr_dataset.csv")'''



import os
import re
import xml.etree.ElementTree as ET
import pandas as pd

# Config (change to argparse if you want flexibility)
images_path = "E:/foordeliver/aids/Project/medic/data/images"
reports_path = "E:/foordeliver/aids/Project/medic/data/reports/ecgen-radiology"
output_csv = "cxr_dataset.csv"

data = []
all_images = os.listdir(images_path)

for report_file in os.listdir(reports_path):
    if not report_file.endswith(".xml"):
        continue

    report_id = report_file.replace(".xml", "")
    report_full_path = os.path.join(reports_path, report_file)

    # Regex match for flexibility
    pattern = re.compile(rf"CXR{report_id}[_\.]")
    matching_images = [img for img in all_images if pattern.search(img)]
    if not matching_images:
        continue

    # For now, pick first image
    image_filename = matching_images[0]
    image_full_path = os.path.join(images_path, image_filename)

    # Parse XML
    try:
        tree = ET.parse(report_full_path)
        root = tree.getroot()
        findings = (root.findtext(".//AbstractText[@Label='FINDINGS']") or "").strip()
        impression = (root.findtext(".//AbstractText[@Label='IMPRESSION']") or "").strip()
    except Exception as e:
        print(f"⚠️ Error parsing {report_file}: {e}")
        continue

    data.append({
        "report_id": report_id,
        "image_path": image_full_path,
        "filename": image_filename,
        "findings": findings,
        "impression": impression,
        "combined_text": f"{findings} {impression}".strip()
    })

# Save
df = pd.DataFrame(data)
df.to_csv(output_csv, index=False)

print(f"✅ Processed {len(df)} image–report pairs")
print(f"📄 Saved to {output_csv}")
