# ------------------ 1. Imports ------------------
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# ------------------ 2. Load Model ------------------
model_path = "E:/foordeliver/aids/cnn_xray_model.h5"  # update if needed
model = load_model(model_path)

# ------------------ 3. Define Class Labels ------------------
# These must match your label mapping during training
class_labels = ["Atelectasis", "Cardiomegaly", "Edema", "No Finding", "Pneumonia"]

# ------------------ 4. Preprocess Function ------------------
def preprocess_image(image_path):
    """
    Preprocess an X-ray image for model prediction
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)   # read as grayscale
    img = cv2.resize(img, (224, 224))                    # resize to 224x224
    img = img / 255.0                                    # normalize to [0,1]
    img = np.expand_dims(img, axis=-1)                   # add channel dimension
    img = np.expand_dims(img, axis=0)                    # add batch dimension
    return img

# ------------------ 5. Generate Report ------------------
def generate_report(image_path):
    """
    Predict disease class and generate a readable report
    """
    img = preprocess_image(image_path)
    preds = model.predict(img)
    predicted_class = np.argmax(preds, axis=1)[0]
    confidence = float(np.max(preds)) * 100
    
    disease = class_labels[predicted_class]
    
    # Basic template-based report
    report = f"""
    🩻 Chest X-ray Report
    --------------------------
    Prediction : {disease}
    Confidence : {confidence:.2f}%
    Findings   : Signs consistent with {disease}.
    Impression : Please correlate clinically.
    """
    return report

# ------------------ 6. Test Example ------------------
test_image_path = "E:/foordeliver/aids/Project/medic/data/images/CXR9_IM-2407-1001.png"  # <-- replace with your X-ray path
print(generate_report(test_image_path))
