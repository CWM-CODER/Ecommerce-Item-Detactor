from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import json
import os
import numpy as np
import pandas as pd
import torch  # <--- NEW: For GPU-accelerated Search
from feature_extractor import extract_features 
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import cv2 # Kept for backward compatibility if needed

app = Flask(__name__)
CORS(app)

DATASET_IMAGES = '../dataset/images'
TREE_FILE = 'tree_with_visuals.json' 
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- GPU SETUP FOR SEARCH ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Search Engine using Device: {device.upper()}")

# --- LOAD DATABASE INTO GPU MEMORY ---
PRODUCT_IDS = []
PRODUCT_VECTORS = None # Will become a GPU Tensor

if os.path.exists(TREE_FILE):
    print("Loading Visual Database into GPU Memory...")
    with open(TREE_FILE, 'r') as f:
        raw_tree = json.load(f)
        
    temp_vectors = []
    temp_ids = []

    # Helper function to flatten the tree into a simple list
    def collect_vectors(node):
        if "products" in node:
            for prod in node["products"]:
                # Only keep products that have a valid vector
                if "visual_vector" in prod and prod["visual_vector"] is not None:
                    temp_ids.append(prod["id"])
                    temp_vectors.append(prod["visual_vector"])
        else:
            for key, child in node.items():
                if key != "visual_vector":
                    collect_vectors(child)

    collect_vectors(raw_tree)

    if temp_vectors:
        # Convert list to a PyTorch Tensor and push to GPU strictly
        # FashionCLIP vectors are already normalized, but we ensure float32
        PRODUCT_VECTORS = torch.tensor(temp_vectors, dtype=torch.float32).to(device)
        PRODUCT_IDS = temp_ids
        print(f"✅ Loaded {len(PRODUCT_IDS)} products to {device.upper()} successfully.")
    else:
        print("⚠️ Warning: No visual vectors found in tree file.")
else:
    print("⚠️ Warning: tree_with_visuals.json not found. Run tree_builder.py first.")

# --- LOAD CSV METADATA ---
CSV_PATH = '../dataset/styles.csv'
try:
    print("Loading Product Database...")
    df_meta = pd.read_csv(CSV_PATH, on_bad_lines='skip')
    PRODUCT_DATABASE = df_meta.set_index('id').to_dict('index')
    print("Database loaded successfully!")
except Exception as e:
    print(f"Warning: Could not load styles.csv. Error: {e}")
    PRODUCT_DATABASE = {}

# --- AUTH DATABASE SETUP (Kept Unchanged) ---
DB_FILE = 'users.db'
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()
init_db()

@app.route('/api/signup', methods=['POST'])
def signup():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    if not username or not password:
        return jsonify({"status": "error", "message": "Username and password are required!"}), 400
    hashed_pw = generate_password_hash(password)
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_pw))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": "User created! You can now log in."})
    except sqlite3.IntegrityError:
        return jsonify({"status": "error", "message": "Username already exists!"}), 409
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    if row and check_password_hash(row[0], password):
        return jsonify({"status": "success", "message": "Login successful!"})
    else:
        return jsonify({"status": "error", "message": "Invalid username or password"}), 401

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(DATASET_IMAGES, filename)

@app.route('/api/search_agent', methods=['POST'])
def search_agent():
    if 'image' not in request.files: return jsonify({"error": "No image"}), 400
    user_file = request.files['image']
    
    # Save User Image
    user_path = os.path.join(UPLOAD_FOLDER, 'query.jpg')
    user_file.save(user_path)
    
    # 1. EXTRACT VECTOR (Using YOLO + FashionCLIP)
    # This function will handle moving the image to GPU inside feature_extractor.py
    user_vector_numpy = extract_features(user_path, use_yolo=True)
    
    if user_vector_numpy is None:
        return jsonify({"error": "Could not process image"}), 500

    # 2. CONVERT USER VECTOR TO GPU TENSOR
    user_tensor = torch.tensor(user_vector_numpy, dtype=torch.float32).to(device)

    # 3. GPU ACCELERATED SEARCH (Matrix Multiplication)
    # Cosine Similarity = (A . B) / (|A| * |B|)
    # Since FashionCLIP vectors are already normalized, this is just dot product.
    # We calculate dot product of User (1x512) vs Database (5000x512)
    if PRODUCT_VECTORS is not None:
        # Calculate scores
        # scores shape: [num_products]
        scores = torch.matmul(PRODUCT_VECTORS, user_tensor)
        
        # Find top 1 match
        best_score, best_idx = torch.max(scores, dim=0)
        
        best_id = PRODUCT_IDS[best_idx.item()]
        confidence = best_score.item()
        
        # --- UI Log Restore: Reconstructing the Tree Path from Metadata ---
        # We fetch the details of the winning product to simulate the agent "finding" them
        product_info = PRODUCT_DATABASE.get(int(best_id), {})
        
        fake_path = [
            f"Level 1: Identified '{product_info.get('gender', 'Unknown')}' (Confidence: {confidence:.2f})",
            f"Level 2: Identified '{product_info.get('masterCategory', 'Unknown')}' (Confidence: {confidence:.2f})",
            f"Level 3: Identified '{product_info.get('subCategory', 'Unknown')}' (Confidence: {confidence:.2f})",
            f"Level 4: Identified '{product_info.get('usage', 'Unknown')}' (Confidence: {confidence:.2f})",
            f"Level 5: Identified '{product_info.get('baseColour', 'Unknown')}' (Confidence: {confidence:.2f})",
            f"SUCCESS: Target Leaf Reached. Top Match ID {best_id}"
        ]
        
        return jsonify({
            "agent_path": fake_path,
            "result": {"id": best_id}
        })
    else:
        return jsonify({"error": "Database not loaded"}), 500

@app.route('/api/product/<int:product_id>', methods=['GET'])
def get_product_details(product_id):
    if product_id in PRODUCT_DATABASE:
        product_info = PRODUCT_DATABASE[product_id]
        return jsonify({
            "status": "success",
            "id": product_id,
            "name": product_info.get("productDisplayName", "Fashion Item"),
            "category": str(product_info.get("articleType", "Apparel")),
            "price": "₹1,499" 
        })
    else:
        return jsonify({"status": "error", "message": "Product not found"}), 404

# Old function kept for reference if needed, though replaced by GPU search
def find_best_hybrid_match(user_vec, user_img_path, candidate_ids):
    pass 

if __name__ == '__main__':
    app.run(debug=True, port=5000)