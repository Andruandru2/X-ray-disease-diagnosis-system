# ---------------- 0. Imports ----------------
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# ---------------- 1. Load Model ----------------
@st.cache_resource
def load_cnn_model():
    model = load_model("cnn_xray_model (2).h5")  # <-- upload to same folder
    return model

model = load_cnn_model()

# ---------------- 2. Define Classes ----------------
CLASS_NAMES = [
    "Atelectasis", "Cardiomegaly", "Consolidation",
    "Edema", "Effusion", "Emphysema",
    "Fibrosis", "Hernia", "Infiltration",
    "Mass", "Nodule", "Pleural_Thickening",
    "Pneumonia", "Pneumothorax", "No Finding"
]

# ---------------- 3. Preprocess Function ----------------
def preprocess_image(img: Image.Image, target_size=(224, 224)):
    img = img.convert("RGB")  # ensure 3 channels
    img = img.resize(target_size)
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # add batch dim
    return img_array

# ---------------- 4. Report Generator ----------------
def generate_report(pred_class, confidence):
    findings_dict = {
        "Atelectasis": "Signs consistent with Atelectasis.",
        "Cardiomegaly": "Enlarged heart shadow detected.",
        "Consolidation": "Opacity suggesting lung consolidation.",
        "Edema": "Findings consistent with pulmonary edema.",
        "Effusion": "Possible pleural effusion present.",
        "Emphysema": "Hyperinflated lungs suggesting emphysema.",
        "Fibrosis": "Fibrotic changes visible.",
        "Hernia": "Hiatal hernia signs detected.",
        "Infiltration": "Diffuse infiltrates noted.",
        "Mass": "Suspicious mass lesion detected.",
        "Nodule": "Pulmonary nodule visible.",
        "Pleural_Thickening": "Pleural thickening observed.",
        "Pneumonia": "Findings suggestive of pneumonia.",
        "Pneumothorax": "Air in pleural space (pneumothorax).",
        "No Finding": "No abnormality detected."
    }
    findings = findings_dict.get(pred_class, "No specific findings.")
    impression = "Please correlate clinically."
    return findings, impression

# ---------------- 5. Streamlit UI ----------------
st.title("🩻 Chest X-ray Disease Classifier & Report Generator")

uploaded_file = st.file_uploader("Upload a Chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Chest X-ray", use_container_width=True)

    # Preprocess
    img_array = preprocess_image(image)

    # Predict
    preds = model.predict(img_array)
    pred_idx = np.argmax(preds, axis=1)[0]
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(np.max(preds)) * 100

    # Generate report
    findings, impression = generate_report(pred_class, confidence)

    # Display report
    st.subheader("📋 Report")
    st.write(f"**Prediction:** {pred_class}")
    st.write(f"**Confidence:** {confidence:.2f}%")
    st.write(f"**Findings:** {findings}")
    st.write(f"**Impression:** {impression}")
