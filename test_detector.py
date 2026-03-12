# test_detector.py
import cv2
import numpy as np
from utils.geometric_validator import GeometricTriangleValidator
from circle_utils.circle_validator import CircleValidator
from square_utils.square_validator import SquareValidator

print("Testing shape detection...")

# Initialize validators
tri_validator = GeometricTriangleValidator()
circle_validator = CircleValidator()
square_validator = SquareValidator()

# Settings
min_area = 500
min_confidence = 0.6

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Simple threshold
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    display = frame.copy()

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        # Check for triangle
        tri_result = tri_validator.validate_contour(contour)
        if tri_result.get('is_triangle', False) and tri_result['confidence'] >= min_confidence:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(display, f"Triangle", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            continue

        # Check for square
        square_result = square_validator.validate_contour(contour)
        if square_result.get('is_square', False) and square_result['confidence'] >= min_confidence:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 3)
            cv2.putText(display, f"Square", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            continue

        # Check for circle
        circle_result = circle_validator.validate_contour(contour)
        if circle_result.get('is_circle', False) and circle_result['confidence'] >= min_confidence:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 3)
            cv2.putText(display, f"Circle", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            continue

    cv2.imshow('Shape Detector Test', display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()