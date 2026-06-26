
# import numpy as np
# import cv2
# from tensorflow.keras.models import load_model # pyright: ignore[reportMissingImports]
# from tensorflow.keras.preprocessing.image import img_to_array # pyright: ignore[reportMissingImports]

# # Load the trained model. Make sure waste_model.h5 is in the same directory.
# waste_model = load_model('waste_model.h5')

# # IMPORTANT: These categories MUST match the folder names in the dataset
# waste_categories = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash','clean']

# def preprocess_image(image_path):
#     """Loads and preprocesses an image for model prediction."""
#     img = cv2.imread(image_path)
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img_resized = cv2.resize(img, (224, 224))
#     img_array = img_to_array(img_resized)
#     img_normalized = img_array.astype(np.float32) / 255.0
#     img_batch = np.expand_dims(img_normalized, axis=0)
#     return img_batch

# def predict_waste(image_path):
#     """Predicts the waste category of an image."""
#     img_batch = preprocess_image(image_path)
#     predictions = waste_model.predict(img_batch)
    
#     predicted_index = int(np.argmax(predictions[0]))
#     confidence = float(np.max(predictions[0]) * 100)
    
#     predicted_label = waste_categories[predicted_index]
        
#     return predicted_label, confidence
import numpy as np
import cv2
from tensorflow.keras.models import load_model # pyright: ignore[reportMissingImports]
from tensorflow.keras.preprocessing.image import img_to_array # pyright: ignore[reportMissingImports]
import os

# --- Configuration ---
MODEL_PATH = 'waste_model.h5'
CONFIDENCE_THRESHOLD = 0.50  # 50% confidence threshold to consider a detection valid

# --- Load Model and Categories ---
try:
    waste_model = load_model(MODEL_PATH)
except (IOError, ImportError):
    raise RuntimeError(f"Error: Model file not found at '{MODEL_PATH}'. Please run train_model.py first.")

# IMPORTANT: The order of categories is determined by ImageDataGenerator.
# We will get this dynamically after training, but for now, you can create a mapping.
# After running train_model.py, it prints the class indices. Update this list to match that order.
# Example: {'cardboard': 0, 'clean': 1, 'glass': 2, 'metal': 3, 'paper': 4, 'plastic': 5, 'trash': 6}
waste_categories = ['cardboard', 'clean', 'glass', 'metal', 'plastic', 'trash']


def preprocess_image(image_path):
    """Loads and preprocesses an image for model prediction."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from path: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (224, 224))
    img_array = img_to_array(img_resized)
    img_normalized = img_array.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch

def predict_waste(image_path):
    """
    Predicts all waste categories present in an image that meet the confidence threshold.
    Returns a list of detected items and a special status for 'clean' images.
    """
    img_batch = preprocess_image(image_path)
    
    # Get predictions for all classes
    predictions = waste_model.predict(img_batch)[0] # Get the first (and only) prediction
    
    detected_items = []
    
    # Iterate through each category and its corresponding prediction probability
    for i, probability in enumerate(predictions):
        if probability > CONFIDENCE_THRESHOLD:
            category = waste_categories[i]
            confidence = float(probability * 100)
            detected_items.append({
                "label": category,
                "confidence": f"{confidence:.2f}"
            })

    # --- Interpret the Results ---
    if not detected_items:
        return "No waste detected.", []

    # Check if 'clean' is the only detected item with high confidence
    is_clean = any(item['label'] == 'clean' for item in detected_items)
    other_waste = any(item['label'] != 'clean' for item in detected_items)

    if is_clean and not other_waste:
        # If the model is confident it's a clean scene, return that status.
        return "Scene appears to be clean.", detected_items
    else:
        # Filter out the 'clean' label if other waste is present
        final_detections = [item for item in detected_items if item['label'] != 'clean']
        if not final_detections:
             return "Scene appears to be clean.", detected_items
        return "Waste detected.", final_detections