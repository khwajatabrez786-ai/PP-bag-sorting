# force_add_final.py
import os
import cv2
import numpy as np
import pickle
from utils.data_manager import DataManager

print("=" * 60)
print("🔥 FORCE ADD IMAGES TO DATASET")
print("=" * 60)


# Simple feature extraction without validation
def extract_simple_features(contour):
    """Extract basic features without complex validation"""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return None

    # Approximate polygon
    epsilon = 0.02 * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)
    vertices = len(approx)

    # Bounding box
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = w / h if h != 0 else 0
    extent = area / (w * h) if (w * h) != 0 else 0

    # Solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area != 0 else 0

    # Return features
    return np.array([vertices, area, perimeter, aspect_ratio, extent, solidity])


# Initialize data manager
dm = DataManager()

# Paths to labeled images
folders = [
    ('data/labeled/triangles', 1),  # 1 = triangle
    ('data/labeled/not_triangles', 0)  # 0 = non-triangle
]

total_added = 0

for folder_path, label in folders:
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        continue

    # Get all image files
    image_files = [f for f in os.listdir(folder_path)
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))
                   and 'meta' not in f]

    print(f"\n📂 Processing {folder_path} - {len(image_files)} images")

    added = 0
    for img_file in image_files:
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path)

        if img is None:
            print(f"  ✗ Cannot read: {img_file}")
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Try different thresholds
        for thresh_val in [100, 127, 150]:
            _, thresh = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                # Get largest contour
                contour = max(contours, key=cv2.contourArea)

                # Extract features
                features = extract_simple_features(contour)

                if features is not None:
                    # Add to dataset
                    dm.X.append(features)
                    dm.y.append(label)
                    dm.image_paths.append(img_path)

                    # Also add to triangle properties if it's a triangle
                    if label == 1:
                        dm.triangle_properties.append({
                            'type': 'Triangle',
                            'confidence': 1.0,
                            'vertices': int(features[0])
                        })

                    added += 1
                    print(f"  ✓ Added: {img_file} (thresh={thresh_val})")
                    break  # Found a good contour, move to next image

    print(f"   Added {added} images from {folder_path}")
    total_added += added

# Save the dataset
dm.save_dataset()

print(f"\n✅ TOTAL ADDED: {total_added} images")
print(f"📊 Final dataset size: {len(dm.X)} samples")

# Verify
print("\n🔍 Quick verification:")
print(f"   Triangles in dataset: {sum(1 for y in dm.y if y == 1)}")
print(f"   Non-triangles in dataset: {sum(1 for y in dm.y if y == 0)}")