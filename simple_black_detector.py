# -*- coding: utf-8 -*-
import cv2
import numpy as np

print("=" * 60)
print("⚫ SIMPLE BLACK OUTLINE DETECTOR")
print("=" * 60)
print("\nControls:")
print("  • Press 'q' to quit")
print("  • Press 's' to save")
print("=" * 60)

# Initialize camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Edge detection (best for black outlines)
    edges = cv2.Canny(gray, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    display = frame.copy()
    triangle_count = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 300:
            continue

        # Approximate polygon
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Check if triangle (3 vertices)
        if len(approx) == 3:
            cv2.drawContours(display, [approx], -1, (0, 255, 0), 3)
            x, y, w, h = cv2.boundingRect(approx)
            cv2.putText(display, "TRIANGLE", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            triangle_count += 1

    # Show info
    cv2.putText(display, f"Triangles: {triangle_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display, "Press 'q' to quit", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Show edge view in corner
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    edges_small = cv2.resize(edges_colored, (160, 120))
    display[10:130, display.shape[1] - 170:display.shape[1] - 10] = edges_small

    cv2.imshow('Black Outline Detector', display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n👋 Done!")
# -*- coding: utf-8 -*-
import cv2
import numpy as np

print("=" * 60)
print("⚫ SIMPLE BLACK OUTLINE DETECTOR")
print("=" * 60)
print("\nControls:")
print("  • Press 'q' to quit")
print("  • Press 's' to save")
print("=" * 60)

# Initialize camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Edge detection (best for black outlines)
    edges = cv2.Canny(gray, 50, 150)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    display = frame.copy()
    triangle_count = 0
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 300:
            continue
        
        # Approximate polygon
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Check if triangle (3 vertices)
        if len(approx) == 3:
            cv2.drawContours(display, [approx], -1, (0, 255, 0), 3)
            x, y, w, h = cv2.boundingRect(approx)
            cv2.putText(display, "TRIANGLE", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            triangle_count += 1
    
    # Show info
    cv2.putText(display, f"Triangles: {triangle_count}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display, "Press 'q' to quit", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Show edge view in corner
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    edges_small = cv2.resize(edges_colored, (160, 120))
    display[10:130, display.shape[1]-170:display.shape[1]-10] = edges_small
    
    cv2.imshow('Black Outline Detector', display)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n👋 Done!")