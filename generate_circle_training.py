# generate_circle_training.py
import cv2
import numpy as np
import os

print("=" * 60)
print("⭕ GENERATING CIRCLE TRAINING IMAGES")
print("=" * 60)

# Create folders
os.makedirs("circle_data/raw/uploaded", exist_ok=True)


def generate_circle(size=300):
    """Generate a perfect black circle"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    center = (size // 2, size // 2)
    radius = size // 3
    cv2.circle(img, center, radius, (0, 0, 0), 3)
    return img


def generate_square(size=300):
    """Generate a square (for NOT circle training)"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    margin = size // 4
    pts = np.array([[margin, margin],
                    [size - margin, margin],
                    [size - margin, size - margin],
                    [margin, size - margin]], np.int32)
    cv2.polylines(img, [pts], True, (0, 0, 0), 3)
    return img


def generate_triangle(size=300):
    """Generate a triangle (for NOT circle training)"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    pts = np.array([[size // 2, size // 4],
                    [size // 4, 3 * size // 4],
                    [3 * size // 4, 3 * size // 4]], np.int32)
    cv2.polylines(img, [pts], True, (0, 0, 0), 3)
    return img


# Generate circles (POSITIVE examples)
print("\n🟡 Generating circles...")
for i in range(30):
    size = np.random.choice([200, 250, 300, 350])
    img = generate_circle(size)
    filename = f"circle_data/raw/uploaded/circle_{i:03d}.jpg"
    cv2.imwrite(filename, img)
    print(f"  ✓ Generated circle {i + 1}/30")

# Generate non-circles (NEGATIVE examples)
print("\n⬜ Generating non-circles (squares, triangles)...")
for i in range(30):
    shape = np.random.choice(['square', 'triangle'])
    size = np.random.choice([200, 250, 300, 350])

    if shape == 'square':
        img = generate_square(size)
        filename = f"circle_data/raw/uploaded/noncircle_square_{i:03d}.jpg"
    else:
        img = generate_triangle(size)
        filename = f"circle_data/raw/uploaded/noncircle_triangle_{i:03d}.jpg"

    cv2.imwrite(filename, img)
    print(f"  ✓ Generated {shape} {i + 1}/30")

print("\n✅ Generated 60 training images (30 circles, 30 non-circles)")
print("📁 Saved to: circle_data/raw/uploaded/")
print("\n👉 NEXT: Run the circle detector and press 'u' to upload these!")