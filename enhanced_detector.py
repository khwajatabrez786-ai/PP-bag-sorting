# enhanced_detector.py
import cv2
import numpy as np
import pickle
import time
from datetime import datetime
from utils.geometric_validator import GeometricTriangleValidator


class EnhancedTriangleDetector:
    def __init__(self, model_path="models/model_latest.pkl"):
        self.validator = GeometricTriangleValidator()
        self.model = None

        # Load ML model if available
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ ML Model loaded")

        print("✅ Geometric validator ready")

        # SENSITIVITY SETTINGS - YOU CAN ADJUST THESE
        self.settings = {
            'min_area': 800,  # Increased to filter small noise
            'max_area': 50000,
            'min_confidence': 0.7,  # Default sensitivity
            'blur_amount': 9,  # More blur = less noise
            'use_geometric': True,
            'use_ml': True,
            'noise_reduction': True
        }

        self.stats = {'detections': 0, 'frames_processed': 0}

    def reduce_noise(self, frame):
        """ aggressive noise reduction """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply heavy Gaussian blur to remove camera noise
        blurred = cv2.GaussianBlur(gray, (self.settings['blur_amount'],
                                          self.settings['blur_amount']), 0)

        # Apply median blur for additional noise removal
        denoised = cv2.medianBlur(blurred, 5)

        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        return enhanced

    def detect_triangles(self, frame):
        """ detect triangles with adjustable sensitivity """
        # Reduce noise
        processed = self.reduce_noise(frame)

        # Multiple threshold values to catch different lighting
        thresholds = [100, 120, 140, 160]
        detections = []

        for thresh_val in thresholds:
            # Apply threshold
            _, thresh = cv2.threshold(processed, thresh_val, 255, cv2.THRESH_BINARY)

            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)

                # Filter by area (size)
                if area < self.settings['min_area']:
                    continue

                if area > self.settings['max_area']:
                    continue

                # Approximate polygon
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)

                # Check if it has 3 vertices (triangle)
                if len(approx) == 3:
                    # Validate with geometric rules
                    result = self.validator.validate_contour(contour)

                    if isinstance(result, dict) and result.get('is_triangle', False):
                        confidence = result.get('confidence', 0)

                        # Apply sensitivity threshold
                        if confidence >= self.settings['min_confidence']:
                            detections.append({
                                'contour': contour,
                                'approx_contour': approx,
                                'confidence': confidence,
                                'type': result.get('type', 'Triangle'),
                                'area': area
                            })

        return detections

    def run(self):
        """ main detection loop """
        print("\n" + "=" * 70)
        print("🔺 ENHANCED TRIANGLE DETECTOR")
        print("=" * 70)
        print("Features:")
        print("  • Advanced noise reduction")
        print("  • Adjustable sensitivity")
        print("=" * 70)

        # Initialize camera
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera Active")
        print("\n🎮 CONTROLS:")
        print("  • 'q' - Quit")
        print("  • 's' - Save screenshot")
        print("  • '+' - INCREASE sensitivity (more detections)")
        print("  • '-' - DECREASE sensitivity (fewer detections)")
        print("  • 'b' - Toggle blur (more/less noise reduction)")
        print(f"\n⚙️ CURRENT SETTINGS:")
        print(f"  • Min Area: {self.settings['min_area']} pixels")
        print(f"  • Min Confidence: {self.settings['min_confidence']}")
        print(f"  • Blur Amount: {self.settings['blur_amount']}")
        print("=" * 70)

        fps = 0
        fps_counter = 0
        fps_start = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 30:
                fps = 30 / (time.time() - fps_start)
                fps_start = time.time()
                fps_counter = 0

            self.stats['frames_processed'] += 1

            # Detect triangles
            detections = self.detect_triangles(frame)
            self.stats['detections'] += len(detections)

            # Draw detections
            display = frame.copy()

            # Show noise-reduced view in corner
            processed = self.reduce_noise(frame)
            preview = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            preview_small = cv2.resize(preview, (320, 240))
            display[10:250, display.shape[1] - 330:display.shape[1] - 10] = preview_small

            for det in detections:
                x, y, w, h = cv2.boundingRect(det['contour'])

                # Color based on confidence
                if det['confidence'] > 0.9:
                    color = (0, 255, 0)  # Green - high
                else:
                    color = (0, 255, 255)  # Yellow - medium

                # Draw bounding box and triangle
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
                cv2.drawContours(display, [det['approx_contour']], -1, color, 3)

                # Label
                label = f"Triangle ({det['confidence']:.2f})"
                cv2.putText(display, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Show info
            cv2.putText(display, f"Triangles: {len(detections)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, f"Confidence: {self.settings['min_confidence']:.2f}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(display, "+ / - to adjust", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Enhanced Triangle Detector', display)

            # Handle keys
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, display)
                print(f"📸 Saved: {filename}")
            elif key == ord('+') or key == ord('='):
                self.settings['min_confidence'] = max(0.3, self.settings['min_confidence'] - 0.05)
                print(f"🔧 Sensitivity INCREASED (min confidence: {self.settings['min_confidence']:.2f})")
            elif key == ord('-') or key == ord('_'):
                self.settings['min_confidence'] = min(1.0, self.settings['min_confidence'] + 0.05)
                print(f"🔧 Sensitivity DECREASED (min confidence: {self.settings['min_confidence']:.2f})")
            elif key == ord('b'):
                self.settings['blur_amount'] = 15 if self.settings['blur_amount'] == 9 else 9
                print(f"🔧 Blur amount: {self.settings['blur_amount']}")

        cap.release()
        cv2.destroyAllWindows()

        print("\n📊 Session Stats:")
        print(f"   Frames: {self.stats['frames_processed']}")
        print(f"   Detections: {self.stats['detections']}")
        print("=" * 70)


if __name__ == "__main__":
    import os

    detector = EnhancedTriangleDetector()
    detector.run()