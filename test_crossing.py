# test_crossing.py
import cv2
import numpy as np

print("Testing line crossing...")

# Create a simple white image
img = np.ones((480, 640, 3), dtype=np.uint8) * 255

# Draw horizontal line
line_y = 240
cv2.line(img, (0, line_y), (640, line_y), (0, 0, 255), 3)

# Create a moving circle
y_pos = 100
direction = 1

while True:
    # Create fresh frame
    frame = img.copy()

    # Draw moving circle
    cv2.circle(frame, (320, y_pos), 30, (0, 255, 0), -1)
    cv2.putText(frame, f"Y: {y_pos}", (250, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # Check if circle crossed line
    if y_pos > line_y - 30 and y_pos < line_y + 30:
        cv2.putText(frame, "CROSSING!", (250, 400),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # Move circle
    y_pos += direction
    if y_pos > 400 or y_pos < 80:
        direction *= -1

    cv2.imshow('Test Crossing', frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()