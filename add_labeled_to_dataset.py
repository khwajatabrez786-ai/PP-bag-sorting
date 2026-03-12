# add_labeled_to_dataset.py
import os
import cv2
from utils.data_manager import DataManager
from utils.geometric_validator import GeometricTriangleValidator

print("=" * 60)
print("📚 ADDING LABELED IMAGES TO TRAINING DATASET")
print("=" * 60)

# Initialize
dm = DataManager()
val = GeometricTriangleValidator()

# Add triangles
tri_folder = 'data/labeled/triangles'
if os.path.exists(tri_folder):
    tri_images = [f for f in os.listdir(tri_folder) if f.endswith('.jpg') and 'meta' not in f]
    print(f"\n🔺 Found {len(tri_images)} triangle images")
    
    tri_added = 0
    for f in tri_images:
        path = os.path.join(tri_folder, f)
        img = cv2.imread(path)
        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                if dm.add_triangle(path, contour):
                    tri_added += 1
                    print(f'  ✓ Added triangle: {f}')
    
    print(f"   Triangles added: {tri_added}")

# Add non-triangles
non_folder = 'data/labeled/not_triangles'
if os.path.exists(non_folder):
    non_images = [f for f in os.listdir(non_folder) if f.endswith('.jpg') and 'meta' not in f]
    print(f"\n⭕ Found {len(non_images)} non-triangle images")
    
    non_added = 0
    for f in non_images:
        path = os.path.join(non_folder, f)
        img = cv2.imread(path)
        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                if dm.add_non_triangle(path, contour):
                    non_added += 1
                    print(f'  ○ Added non-triangle: {f}')
    
    print(f"   Non-triangles added: {non_added}")

# Show final stats
stats = dm.get_stats()
print(f"\n📊 Final Dataset Statistics:")
print(f"   Total samples: {stats['total_samples']}")
print(f"   Triangles: {stats['triangles']}")
print(f"   Non-triangles: {stats['non_triangles']}")