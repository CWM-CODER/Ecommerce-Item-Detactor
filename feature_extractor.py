import os
import numpy as np

# --- 1. LEGACY IMPORTS (For MobileNetV2) ---
# We keep these so we don't break your old code block
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.preprocessing import image as tf_image

# --- 2. NEW IMPORTS (For YOLO + FashionCLIP + GPU) ---
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from ultralytics import YOLO

# --- GPU SETUP ---
# We strictly check for CUDA (NVIDIA GPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Feature Extractor Device: {device.upper()}")

# ==========================================
# MODEL 1: LEGACY MOBILENET V2 (Kept as requested)
# ==========================================
try:
    # We exclude the top layer because we want the "Features"
    mobilenet_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    print("✅ MobileNetV2 loaded (Legacy).")
except Exception as e:
    print(f"❌ Error loading MobileNetV2: {e}")
    mobilenet_model = None

def extract_features_mobilenet(img_path):
    """
    YOUR ORIGINAL FUNCTION (Renamed to preserve it).
    Converts an image file into a generic Feature Vector (list of 1280 numbers).
    """
    if not os.path.exists(img_path) or mobilenet_model is None:
        return None

    try:
        # 1. Load and Resize
        img = tf_image.load_img(img_path, target_size=(224, 224))
        img_data = tf_image.img_to_array(img)
        img_data = np.expand_dims(img_data, axis=0)
        
        # 2. Preprocess
        img_data = preprocess_input(img_data)
        
        # 3. Extract Features
        features = mobilenet_model.predict(img_data, verbose=0)
        
        # 4. Flatten and Normalize
        flattened_features = features.flatten()
        norm = np.linalg.norm(flattened_features)
        if norm == 0: 
            return flattened_features
        return flattened_features / norm

    except Exception as e:
        print(f"Error extracting MobileNet features: {e}")
        return None

# ==========================================
# MODEL 2: NEW SUPER-PIPELINE (YOLO + FashionCLIP)
# ==========================================

# A. Load YOLOv8 (The "Eye" - Object Detection)
try:
    yolo_model = YOLO('yolov8n.pt') # Downloads automatically
    yolo_model.to(device) # Move to GPU
    print(f"✅ YOLOv8 loaded on {device.upper()}.")
except Exception as e:
    print(f"❌ Error loading YOLO: {e}")
    yolo_model = None

# B. Load FashionCLIP (The "Brain" - Style & Color)
try:
    model_id = "patrickjohncyh/fashion-clip"
    fashion_model = CLIPModel.from_pretrained(model_id).to(device) # Move to GPU
    fashion_processor = CLIPProcessor.from_pretrained(model_id)
    print(f"✅ FashionCLIP loaded on {device.upper()}.")
except Exception as e:
    print(f"❌ Error loading FashionCLIP: {e}")
    fashion_model = None

def extract_features(img_path, use_yolo=True):
    """
    THE NEW MAIN FUNCTION.
    Used by app.py and tree_builder.py.
    Pipeline: YOLO Detect -> Crop -> FashionCLIP -> GPU Vector
    """
    if fashion_model is None: 
        print("FashionCLIP model not loaded.")
        return None
    
    try:
        # 1. Open Image (PIL Library)
        image = Image.open(img_path).convert("RGB")
        
        # 2. YOLO STEP: Auto-Crop the Fashion Item
        # We only do this if use_yolo is True (for User Uploads)
        if use_yolo and yolo_model:
            # Run inference on GPU
            results = yolo_model(image, verbose=False, device=device)
            
            for result in results:
                boxes = result.boxes
                if len(boxes) > 0:
                    # Find box with highest confidence
                    # .cpu().numpy() is needed to bring GPU tensor back to CPU for cropping
                    box_data = boxes[0].xyxy[0].cpu().numpy() 
                    x1, y1, x2, y2 = map(int, box_data)
                    
                    # Add a tiny margin (padding) so we don't cut tight edges
                    W, H = image.size
                    x1 = max(0, x1 - 10)
                    y1 = max(0, y1 - 10)
                    x2 = min(W, x2 + 10)
                    y2 = min(H, y2 + 10)
                    
                    # Crop the image
                    image = image.crop((x1, y1, x2, y2))
                    print(f"   -> [YOLO] Object detected & cropped: {x1},{y1} to {x2},{y2}")
                    break

        # 3. FASHIONCLIP STEP: Extract Vector
        # Prepare inputs for GPU
        inputs = fashion_processor(images=image, return_tensors="pt").to(device)
        
        # Run AI on GPU (no_grad makes it faster and uses less VRAM)
        with torch.no_grad():
            image_features = fashion_model.get_image_features(**inputs)
        
        # 4. Normalize and Return as Numpy Array (for app.py to handle)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features.cpu().numpy().flatten()

    except Exception as e:
        print(f"Error in extract_features pipeline: {e}")
        return None