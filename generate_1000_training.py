# generate_1000_training.py
import cv2
import numpy as np
import os
import random

print("=" * 70)
print("📸 GENERATING 1000 IMAGES FOR EACH SHAPE")
print("=" * 70)

# Create folders for each shape
folders = [
    "data/raw/uploaded",  # Triangles
    "circle_data/raw/uploaded",  # Circles
    "square_data/raw/uploaded"  # Squares
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    # Clear folder first
    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        if os.path.isfile(file_path):
            os.remove(file_path)
    print(f"✅ Cleared: {folder}")


def generate_triangle(size=300, rotation=0, thickness=3):
    """Generate triangle with variations"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    # Random triangle points
    margin = size // 5
    pts = np.array([
        [random.randint(margin, size - margin), random.randint(margin, size - margin)],
        [random.randint(margin, size - margin), random.randint(margin, size - margin)],
        [random.randint(margin, size - margin), random.randint(margin, size - margin)]
    ], np.int32)

    # Ensure it's a valid triangle (not too small)
    area = cv2.contourArea(pts)
    while area < size * size * 0.1:
        pts = np.array([
            [random.randint(margin, size - margin), random.randint(margin, size - margin)],
            [random.randint(margin, size - margin), random.randint(margin, size - margin)],
            [random.randint(margin, size - margin), random.randint(margin, size - margin)]
        ], np.int32)
        area = cv2.contourArea(pts)

    if rotation != 0:
        center = (size // 2, size // 2)
        M = cv2.getRotationMatrix2D(center, rotation, 1.0)
        pts = cv2.transform(np.array([pts]), M)[0].astype(np.int32)

    cv2.polylines(img, [pts], True, (0, 0, 0), thickness)
    return img


def generate_circle(size=300, thickness=3):
    """Generate circle with variations"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    center = (random.randint(size // 4, 3 * size // 4),
              random.randint(size // 4, 3 * size // 4))
    radius = random.randint(size // 6, size // 3)
    cv2.circle(img, center, radius, (0, 0, 0), thickness)
    return img


def generate_square(size=300, rotation=0, thickness=3):
    """Generate square with variations"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    margin = random.randint(size // 6, size // 3)
    pts = np.array([
        [margin, margin],
        [size - margin, margin],
        [size - margin, size - margin],
        [margin, size - margin]
    ], np.int32)

    # Random aspect ratio (mix of squares and rectangles)
    if random.random() > 0.5:  # 50% squares, 50% rectangles
        # Make it a rectangle
        stretch = random.uniform(1.5, 2.5)
        if random.random() > 0.5:
            pts[1][0] = int(size - margin * stretch)
            pts[2][0] = int(size - margin * stretch)
        else:
            pts[2][1] = int(size - margin * stretch)
            pts[3][1] = int(size - margin * stretch)

    if rotation != 0:
        center = (size // 2, size // 2)
        M = cv2.getRotationMatrix2D(center, rotation, 1.0)
        pts = cv2.transform(np.array([pts]), M)[0].astype(np.int32)

    cv2.polylines(img, [pts], True, (0, 0, 0), thickness)
    return img


# Generate 1000 triangles
print("\n🔺 Generating 1000 TRIANGLES...")
for i in range(1000):
    size = random.choice([200, 250, 300, 350, 400])
    rotation = random.choice([0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165])
    thickness = random.choice([2, 3, 4])

    img = generate_triangle(size, rotation, thickness)
    filename = f"data/raw/uploaded/triangle_{i:04d}_s{size}_r{rotation}.jpg"
    cv2.imwrite(filename, img)

    if (i + 1) % 100 == 0:
        print(f"  ✓ Generated {i + 1} triangles")

# Generate 1000 circles
print("\n⭕ Generating 1000 CIRCLES...")
for i in range(1000):
    size = random.choice([200, 250, 300, 350, 400])
    thickness = random.choice([2, 3, 4])

    img = generate_circle(size, thickness)
    filename = f"circle_data/raw/uploaded/circle_{i:04d}_s{size}.jpg"
    cv2.imwrite(filename, img)

    if (i + 1) % 100 == 0:
        print(f"  ✓ Generated {i + 1} circles")

# Generate 1000 squares (mix of squares and rectangles)
print("\n🟦 Generating 1000 SQUARES and RECTANGLES...")
for i in range(1000):
    size = random.choice([200, 250, 300, 350, 400])
    rotation = random.choice([0, 15, 30, 45, 60, 75, 90])
    thickness = random.choice([2, 3, 4])

    img = generate_square(size, rotation, thickness)
    filename = f"square_data/raw/uploaded/square_{i:04d}_s{size}_r{rotation}.jpg"
    cv2.imwrite(filename, img)

    if (i + 1) % 100 == 0:
        print(f"  ✓ Generated {i + 1} squares")

print("\n" + "=" * 70)
print("✅ GENERATION COMPLETE!")
print("=" * 70)
print(f"📊 Triangles: 1000 images in data/raw/uploaded/")
print(f"📊 Circles:   1000 images in circle_data/raw/uploaded/")
print(f"📊 Squares:   1000 images in square_data/raw/uploaded/")
print(f"📈 TOTAL:     3000 training images generated!")
print("=" * 70)
print("\n👉 NEXT: Train triangles first!")
print("   python ultimate_auto_triangle_detector.py")
print("   Then type 'ug' to upload, 't' to train")