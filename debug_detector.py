import cv2
import numpy as np
from ultimate_shape_detector_v2 import UltimateShapeDetectorV2

print("=" * 60)
print("🔍 DETECTOR DEBUG TOOL")
print("=" * 60)

# Create detector
detector = UltimateShapeDetectorV2()

# Create a test image with all three shapes
test_img = np.ones((600, 800, 3), dtype=np.uint8) * 255

# Draw a triangle (B1) - GREEN in outline
pts = np.array([[150, 150], [300, 300], [50, 300]], np.int32)
pts = pts.reshape((-1, 1, 2))
cv2.polylines(test_img, [pts], True, (0, 0, 0), 3)  # Black outline
cv2.putText(test_img, "TRIANGLE", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

# Draw a circle (B2) - YELLOW
cv2.circle(test_img, (500, 200), 80, (0, 0, 0), 3)  # Black outline
cv2.putText(test_img, "CIRCLE", (460, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

# Draw a square (B3) - BLUE
cv2.rectangle(test_img, (200, 400), (350, 550), (0, 0, 0), 3)  # Black outline
cv2.putText(test_img, "SQUARE", (240, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

print("\n📸 Testing detection on synthetic image...")
print("Image contains: 1 Triangle, 1 Circle, 1 Square\n")

# Run detection
detections = detector.detect_all_shapes(test_img)

# Print results
print("=" * 60)
print("📊 DETECTION RESULTS:")
print("=" * 60)
print(f"🔺 Triangles detected: {len(detections['triangles'])}")
for i, det in enumerate(detections['triangles']):
    print(f"   Triangle {i+1}: Confidence = {det['confidence']:.2f}, Area = {det['area']}")

print(f"\n⭕ Circles detected: {len(detections['circles'])}")
for i, det in enumerate(detections['circles']):
    print(f"   Circle {i+1}: Confidence = {det['confidence']:.2f}, Area = {det['area']}")

print(f"\n🟦 Squares detected: {len(detections['squares'])}")
for i, det in enumerate(detections['squares']):
    print(f"   Square {i+1}: Confidence = {det['confidence']:.2f}, Area = {det['area']}")

print("\n" + "=" * 60)

# Draw detections on image
result_img = test_img.copy()

# Draw triangles in GREEN
for det in detections['triangles']:
    x, y, w, h = cv2.boundingRect(det['contour'])
    cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.putText(result_img, f"B1", (x+10, y+30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

# Draw circles in YELLOW
for det in detections['circles']:
    x, y, w, h = cv2.boundingRect(det['contour'])
    cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 255, 255), 3)
    cv2.putText(result_img, f"B2", (x+10, y+30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

# Draw squares in BLUE
for det in detections['squares']:
    x, y, w, h = cv2.boundingRect(det['contour'])
    cv2.rectangle(result_img, (x, y), (x+w, y+h), (255, 0, 0), 3)
    cv2.putText(result_img, f"B3", (x+10, y+30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

# Show the images
cv2.imshow("Original Test Image", test_img)
cv2.imshow("Detected Shapes", result_img)

print("\n👁️ Showing images. Press any key to close...")
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\n✅ Debug complete")