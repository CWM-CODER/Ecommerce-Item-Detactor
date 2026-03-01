import pandas as pd
import json
import os
import numpy as np
import torch
# Import the new Super-Pipeline function
from feature_extractor import extract_features 

CSV_PATH = '../dataset/styles.csv'
IMAGES_DIR = '../dataset/images'
OUTPUT_FILE = 'tree_with_visuals.json'

def build_visual_tree():
    print("Reading CSV...")
    df = pd.read_csv(CSV_PATH, on_bad_lines='skip')
    
    # Filter valid rows
    df = df.dropna(subset=['gender', 'masterCategory', 'subCategory', 'usage', 'baseColour', 'id'])
    
    # We will build a temporary structure to hold Image IDs
    temp_tree = {}

    print("Organizing Data...")
    for index, row in df.iterrows():
        # --- LOGIC RESTORED: Gender First, Color Last ---
        path = [
            str(row['gender']).strip(),          # Level 1 (Broadest Group)
            str(row['masterCategory']).strip(),  # Level 2 (Apparel vs Footwear)
            str(row['subCategory']).strip(),     # Level 3 (Shoes vs Sandals)
            str(row['usage']).strip(),           # Level 4 (Casual vs Sports)
            str(row['baseColour']).strip()       # Level 5 (Specific Detail)
        ]
        pid = str(row['id'])

        current = temp_tree
        for node in path:
            if node not in current:
                current[node] = {}
            current = current[node]
        
        if "products" not in current:
            current["products"] = []
        current["products"].append(pid)

    # NOW: CALCULATE VISUAL VECTORS FOR EACH NODE
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Calculating Visual Vectors using FashionCLIP on {device.upper()}...")
    print("(Note: YOLO is disabled for dataset generation to speed up processing)")
    
    final_tree = process_node_visuals(temp_tree)

    # Save
    # We use a custom encoder because numpy arrays can't be saved to JSON directly
    def np_encoder(object):
        if isinstance(object, np.generic):
            return object.item()
        if isinstance(object, np.ndarray):
            return object.tolist()
        
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(final_tree, f, default=np_encoder)
    
    print(f"Done! Saved to {OUTPUT_FILE}")

def process_node_visuals(node):
    """
    Recursive function: 
    1. Goes to the leaf nodes (Products).
    2. Calculates FashionCLIP vector for EVERY product.
    3. Calculates Average Vector for the Category (Node).
    """
    # Base case: If we are at a leaf (product list)
    if "products" in node:
        product_ids = node["products"]
        enriched_products = []
        vectors = []
        
        print(f"  -> Processing leaf with {len(product_ids)} products...")
        
        for pid in product_ids:
            img_path = os.path.join(IMAGES_DIR, f"{pid}.jpg")
            
            # Only process if image exists
            if os.path.exists(img_path):
                # USE FASHIONCLIP (No YOLO for dataset images)
                vec = extract_features(img_path, use_yolo=False)
                
                if vec is not None:
                    vectors.append(vec)
                    # IMPORTANT: Save the individual vector for the product
                    # This allows app.py to do the flat search
                    enriched_products.append({
                        "id": pid,
                        "visual_vector": vec
                    })
        
        # Calculate Average for this Leaf Node (e.g. "Red Men's Shoes")
        node_avg = None
        if vectors:
            node_avg = np.mean(vectors, axis=0)
            
        return {
            "products": enriched_products,
            "visual_vector": node_avg
        }

    new_node = {}
    all_child_vectors = []
    
    # Go through children (e.g., "Men", "Women")
    for key, child_node in node.items():
        if key in ["products", "visual_vector"]: continue
        
        # 1. Recursively process children first
        processed_child = process_node_visuals(child_node)
        
        # 2. Collect child's average vector to calculate THIS node's average
        if "visual_vector" in processed_child and processed_child["visual_vector"] is not None:
            all_child_vectors.append(processed_child["visual_vector"])
            
        new_node[key] = processed_child
        
    # Calculate Average Vector for this Node (e.g. "Men")
    if all_child_vectors:
        new_node["visual_vector"] = np.mean(all_child_vectors, axis=0)
    else:
        new_node["visual_vector"] = None
        
    return new_node

if __name__ == "__main__":
    build_visual_tree()