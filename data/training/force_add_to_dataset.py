# force_add_to_dataset.py
import os
import cv2
import numpy as np
from utils.data_manager import DataManager
from utils.geometric_validator import GeometricTriangleValidator


def add_labeled_images_to_dataset():
    print("=" * 60)
    print("📚 ADDING LABELED IMAGES TO DATASET")
    print("=" * 60)

    data_manager = DataManager()
    validator = GeometricTriangleValidator()

    # Add triangles
    triangles_folder = "data/labeled/triangles"
    if os.path.exists(triangles_folder):
        triangle_images = [f for f in os.listdir(triangles_folder)
                           if f.endswith('.jpg') and 'meta' not in f]
        print(f"\n🔺 Found {len(triangle_images)} triangle images")

        triangles_added = 0
        for img_file in triangle_images:
            img_path = os.path.join(triangles_folder, img_file)

            # Extract contour
            img = cv2.imread(img_path)
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    if data_manager.add_triangle(img_path, contour):
                        triangles_added += 1
                        print(f"  ✓ Added triangle: {img_file}")

        print(f"   Triangles added: {triangles_added}")

    # Add non-triangles
    non_folder = "data/labeled/not_triangles"
    if os.path.exists(non_folder):
        non_images = [f for f in os.listdir(non_folder)
                      if f.endswith('.jpg') and 'meta' not in f]
        print(f"\n⭕ Found {len(non_images)} non-triangle images")

        non_added = 0
        for img_file in non_images:
            img_path = os.path.join(non_folder, img_file)

            # Extract contour
            img = cv2.imread(img_path)
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    if data_manager.add_non_triangle(img_path, contour):
                        non_added += 1
                        print(f"  ○ Added non-triangle: {img_file}")

        print(f"   Non-triangles added: {non_added}")

    # Show final stats
    stats = data_manager.get_stats()
    print(f"\n📊 Final Dataset Statistics:")
    print(f"   Total samples: {stats['total_samples']}")
    print(f"   Triangles: {stats['triangles']}")
    print(f"   Non-triangles: {stats['non_triangles']}")


if __name__ == "__main__":
    add_labeled_images_to_dataset()