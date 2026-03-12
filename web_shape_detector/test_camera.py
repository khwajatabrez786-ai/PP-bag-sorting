import cv2
import time

print("Testing camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Failed to open camera with CAP_DSHOW, trying default...")
    cap = cv2.VideoCapture(0)

if cap.isOpened():
    print("✅ Camera opened successfully")

    # Try to read a frame
    ret, frame = cap.read()
    if ret:
        print(f"✅ Frame captured: {frame.shape}")

        # Save a test image
        cv2.imwrite('test_frame.jpg', frame)
        print("✅ Test frame saved as 'test_frame.jpg'")

        # Show FPS
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"Camera FPS: {fps}")
    else:
        print("❌ Failed to capture frame")

    cap.release()
else:
    print("❌ Could not open camera")

print("Test complete")