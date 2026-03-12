# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
from datetime import datetime

print("=" * 60)
print("📐 BLACK OUTLINE TRIANGLE GENERATOR")
print("=" * 60)

# Create output folder
output_folder = "generated_triangles"
os.makedirs(output_folder, exist_ok=True)


def generate_triangle_image(size=300, triangle_type='random', filename=None):
    """
    Generate a black outline triangle on white background
    """
    # Create white background
    img = np.ones((size, size, 3), dtype=np.uint8) * 255

    # Calculate margins
    margin = 50
    center = size // 2

    if triangle_type == 'equilateral':
        # Equilateral triangle
        height = int(size * 0.7)
        base = int(height * 2 / np.sqrt(3))
        pts = np.array([
            [center - base // 2, center + height // 2],
            [center + base // 2, center + height // 2],
            [center, center - height // 2]
        ], np.int32)

    elif triangle_type == 'right':
        # Right triangle
        leg = int(size * 0.6)
        pts = np.array([
            [center - leg // 2, center + leg // 2],
            [center + leg // 2, center + leg // 2],
            [center - leg // 2, center - leg // 2]
        ], np.int32)

    elif triangle_type == 'isosceles':
        # Isosceles triangle
        base = int(size * 0.6)
        height = int(size * 0.7)
        pts = np.array([
            [center - base // 2, center + height // 2],
            [center + base // 2, center + height // 2],
            [center, center - height // 2]
        ], np.int32)

    else:  # random triangle
        # Generate random points within bounds
        pts = np.array([
            [np.random.randint(margin, size - margin),
             np.random.randint(margin, size - margin)],
            [np.random.randint(margin, size - margin),
             np.random.randint(margin, size - margin)],
            [np.random.randint(margin, size - margin),
             np.random.randint(margin, size - margin)]
        ], np.int32)

    # Draw black outline (thick line)
    cv2.polylines(img, [pts], True, (0, 0, 0), 3)

    # Add small circles at vertices to emphasize corners (optional)
    for pt in pts:
        cv2.circle(img, tuple(pt), 4, (0, 0, 0), -1)

    if filename:
        cv2.imwrite(filename, img)

    return img, pts


# Generate multiple variations
print("\n🔄 Generating triangle images...")

# Different types
types = ['equilateral', 'right', 'isosceles', 'random']
angles = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]
sizes = [200, 250, 300, 350, 400]

total = 0
for i, tri_type in enumerate(types):
    for angle in angles[:5]:  # Use first 5 angles for demo (can increase)
        for size in sizes[:3]:  # Use first 3 sizes
            # Create filename
            filename = os.path.join(output_folder,
                                    f"triangle_{tri_type}_a{angle}_s{size}_{total:03d}.png")

            # Generate base triangle
            img, pts = generate_triangle_image(size=size, triangle_type=tri_type)

            # Rotate if needed
            if angle > 0:
                h, w = img.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                img = cv2.warpAffine(img, M, (w, h),
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(255, 255, 255))

            cv2.imwrite(filename, img)
            total += 1
            print(f"  ✓ Generated: {os.path.basename(filename)}")

print(f"\n✅ Generated {total} black outline triangle images")
print(f"📁 Saved to: {output_folder}/")

# Also create some with different line thicknesses
print("\n📏 Generating thickness variations...")
thicknesses = [2, 3, 4, 5]
for i, thickness in enumerate(thicknesses):
    img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    pts = np.array([[150, 50], [50, 250], [250, 250]], np.int32)
    cv2.polylines(img, [pts], True, (0, 0, 0), thickness)

    filename = os.path.join(output_folder, f"triangle_thickness{thickness}_{i}.png")
    cv2.imwrite(filename, img)
    total += 1
    print(f"  ✓ Generated: {os.path.basename(filename)}")

print(f"\n📊 Total images generated: {total}")
print("=" * 60)
print("✅ Ready for training!")
print(f"   Next: python add_to_dataset.py")
print("=" * 60)
# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
from datetime import datetime

print("=" * 60)
print("📐 BLACK OUTLINE TRIANGLE GENERATOR")
print("=" * 60)

# Create output folder
output_folder = "generated_triangles"
os.makedirs(output_folder, exist_ok=True)

def generate_triangle_image(size=300, triangle_type='random', filename=None):
    """
    Generate a black outline triangle on white background
    """
    # Create white background
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    
    # Calculate margins
    margin = 50
    center = size // 2
    
    if triangle_type == 'equilateral':
        # Equilateral triangle
        height = int(size * 0.7)
        base = int(height * 2 / np.sqrt(3))
        pts = np.array([
            [center - base//2, center + height//2],
            [center + base//2, center + height//2],
            [center, center - height//2]
        ], np.int32)
        
    elif triangle_type == 'right':
        # Right triangle
        leg = int(size * 0.6)
        pts = np.array([
            [center - leg//2, center + leg//2],
            [center + leg//2, center + leg//2],
            [center - leg//2, center - leg//2]
        ], np.int32)
        
    elif triangle_type == 'isosceles':
        # Isosceles triangle
        base = int(size * 0.6)
        height = int(size * 0.7)
        pts = np.array([
            [center - base//2, center + height//2],
            [center + base//2, center + height//2],
            [center, center - height//2]
        ], np.int32)
        
    else:  # random triangle
        # Generate random points within bounds
        pts = np.array([
            [np.random.randint(margin, size-margin), 
             np.random.randint(margin, size-margin)],
            [np.random.randint(margin, size-margin), 
             np.random.randint(margin, size-margin)],
            [np.random.randint(margin, size-margin), 
             np.random.randint(margin, size-margin)]
        ], np.int32)
    
    # Draw black outline (thick line)
    cv2.polylines(img, [pts], True, (0, 0, 0), 3)
    
    # Add small circles at vertices to emphasize corners (optional)
    for pt in pts:
        cv2.circle(img, tuple(pt), 4, (0, 0, 0), -1)
    
    if filename:
        cv2.imwrite(filename, img)
    
    return img, pts

# Generate multiple variations
print("\n🔄 Generating triangle images...")

# Different types
types = ['equilateral', 'right', 'isosceles', 'random']
angles = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]
sizes = [200, 250, 300, 350, 400]

total = 0
for i, tri_type in enumerate(types):
    for angle in angles[:5]:  # Use first 5 angles for demo (can increase)
        for size in sizes[:3]:  # Use first 3 sizes
            # Create filename
            filename = os.path.join(output_folder, 
                                   f"triangle_{tri_type}_a{angle}_s{size}_{total:03d}.png")
            
            # Generate base triangle
            img, pts = generate_triangle_image(size=size, triangle_type=tri_type)
            
            # Rotate if needed
            if angle > 0:
                h, w = img.shape[:2]
                center = (w//2, h//2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                img = cv2.warpAffine(img, M, (w, h), 
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(255, 255, 255))
            
            cv2.imwrite(filename, img)
            total += 1
            print(f"  ✓ Generated: {os.path.basename(filename)}")

print(f"\n✅ Generated {total} black outline triangle images")
print(f"📁 Saved to: {output_folder}/")

# Also create some with different line thicknesses
print("\n📏 Generating thickness variations...")
thicknesses = [2, 3, 4, 5]
for i, thickness in enumerate(thicknesses):
    img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    pts = np.array([[150, 50], [50, 250], [250, 250]], np.int32)
    cv2.polylines(img, [pts], True, (0, 0, 0), thickness)
    
    filename = os.path.join(output_folder, f"triangle_thickness{thickness}_{i}.png")
    cv2.imwrite(filename, img)
    total += 1
    print(f"  ✓ Generated: {os.path.basename(filename)}")

print(f"\n📊 Total images generated: {total}")
print("=" * 60)
print("✅ Ready for training!")
print(f"   Next: python add_to_dataset.py")
print("=" * 60)
