# generate_square_training.py
import cv2
import numpy as np
import os
from datetime import datetime

print("=" * 70)
print("🟦 GENERATING SQUARE TRAINING IMAGES")
print("=" * 70)
print("These images will be used for:")
print("  • Training the square detector")
print("=" * 70)

# Create folders
os.makedirs("square_data/raw/uploaded", exist_ok=True)


def generate_square(size=300, rotation=0, line_thickness=3):
    """Generate a square with optional rotation"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    margin = size // 4

    # Create square points
    pts = np.array([[margin, margin],
                    [size - margin, margin],
                    [size - margin, size - margin],
                    [margin, size - margin]], dtype=np.float32)

    # Rotate if needed
    if rotation != 0:
        center = (size / 2.0, size / 2.0)
        M = cv2.getRotationMatrix2D(center, float(rotation), 1.0)
        pts = cv2.transform(np.array([pts]), M)[0]
        pts = pts.astype(np.int32)
    else:
        pts = pts.astype(np.int32)

    cv2.polylines(img, [pts], True, (0, 0, 0), line_thickness)

    # Add corner dots
    for pt in pts:
        cv2.circle(img, tuple(pt), 4, (0, 0, 0), -1)

    return img, pts


def generate_rectangle(size=300, rotation=0):
    """Generate a rectangle (for non-square training)"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    w = size // 2
    h = size // 3
    x1 = (size - w) // 2
    y1 = (size - h) // 2
    x2 = x1 + w
    y2 = y1 + h

    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

    if rotation != 0:
        center = (size / 2.0, size / 2.0)
        M = cv2.getRotationMatrix2D(center, float(rotation), 1.0)
        pts = cv2.transform(np.array([pts]), M)[0]
        pts = pts.astype(np.int32)
    else:
        pts = pts.astype(np.int32)

    cv2.polylines(img, [pts], True, (0, 0, 0), 3)
    return img


def generate_triangle(size=300):
    """Generate a triangle (for non-square training)"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    pts = np.array([[size // 2, size // 4],
                    [size // 4, 3 * size // 4],
                    [3 * size // 4, 3 * size // 4]], np.int32)
    cv2.polylines(img, [pts], True, (0, 0, 0), 3)
    return img


def generate_circle(size=300):
    """Generate a circle (for non-square training)"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    center = (size // 2, size // 2)
    radius = size // 3
    cv2.circle(img, center, radius, (0, 0, 0), 3)
    return img


# Generate squares (POSITIVE examples)
print("\n🟦 Generating squares...")
for i in range(100):
    size = np.random.choice([200, 250, 300, 350, 400])
    rotation = np.random.choice([0, 15, 30, 45, 60, 75, 90])
    thickness = np.random.choice([2, 3, 4])

    img, _ = generate_square(size, rotation, thickness)
    filename = f"square_data/raw/uploaded/square_{i:03d}_size{size}_rot{rotation}.jpg"
    cv2.imwrite(filename, img)

    if (i + 1) % 10 == 0:
        print(f"  ✓ Generated {i + 1} squares...")

# Generate non-squares (NEGATIVE examples)
print("\n⬜ Generating non-squares (rectangles, triangles, circles)...")
for i in range(100):
    shape = np.random.choice(['rectangle', 'triangle', 'circle'])
    size = np.random.choice([200, 250, 300, 350])

    if shape == 'rectangle':
        rotation = np.random.choice([0, 30, 60])
        img = generate_rectangle(size, rotation)
        filename = f"square_data/raw/uploaded/nonsquare_rect_{i:03d}.jpg"
    elif shape == 'triangle':
        img = generate_triangle(size)
        filename = f"square_data/raw/uploaded/nonsquare_tri_{i:03d}.jpg"
    else:
        img = generate_circle(size)
        filename = f"square_data/raw/uploaded/nonsquare_circle_{i:03d}.jpg"

    cv2.imwrite(filename, img)

    if (i + 1) % 10 == 0:
        print(f"  ✓ Generated {i + 1} non-squares...")

print("\n" + "=" * 70)
print("✅ GENERATION COMPLETE")
print("=" * 70)
print(f"📊 100 square images in square_data/raw/uploaded/")
print(f"📊 100 non-square images in square_data/raw/uploaded/")
print(f"📊 Total: 200 images ready for training")
print("=" * 70)
print("\n👉 NEXT: Run ultimate_auto_square_detector.py and type 'ug' to upload")