# fixed_detector.py
import os
import cv2
import numpy as np
import pickle
import time
from datetime import datetime
from utils.geometric_validator import GeometricTriangleValidator


class FixedTriangleDetector:
    def __init__(self, model_path="models/model_latest.pkl"):
        self.validator = GeometricTriangleValidator()
        self.model = None

        # Load ML model if available
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ ML Model loaded")

        print("✅ Geometric validator ready")

        # SENSITIVITY SETTINGS - CORRECTLY LABELED
        self.settings = {
            'min_area': 300,  # Minimum size to consider
            'max_area': 50000,
            'canny_threshold1': 50,  # Edge detection low threshold
            'canny_threshold2': 150,  # Edge detection high threshold
            'min_confidence': 0.6,  # Lower = MORE sensitive, Higher = LESS sensitive
            'black_intensity': 70,  # How dark "black" should be
        }

        self.stats = {'detections': 0, 'frames_processed': 0}

    def detect_black_outlines(self, frame):
        """
        Specialized method to detect black outlined triangles
        This is the same working version from your original detector
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Method 1: Edge detection (best for black outlines)
        edges = cv2.Canny(gray, self.settings['canny_threshold1'],
                          self.settings['canny_threshold2'])

        # Method 2: Black color detection
        _, black_mask = cv2.threshold(gray, self.settings['black_intensity'],
                                      255, cv2.THRESH_BINARY_INV)

        # Combine both methods
        combined = cv2.bitwise_or(edges, black_mask)

        # Dilate slightly to connect broken edges
        kernel = np.ones((2, 2), np.uint8)  # Smaller kernel = less noise
        dilated = cv2.dilate(combined, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        detections = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter by area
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
        """Main detection loop with working controls"""
        print("\n" + "=" * 70)
        print("⬛ FIXED BLACK OUTLINE DETECTOR")
        print("=" * 70)
        print("Features:")
        print("  • Detects black outlined triangles")
        print("  • Working sensitivity controls")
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
        print("  • '+' - INCREASE sensitivity (MORE detections)")
        print("  • '-' - DECREASE sensitivity (FEWER detections)")
        print("  • 'r' - Reset to default")
        print(f"\n⚙️ CURRENT SETTINGS:")
        print(f"  • Min Area: {self.settings['min_area']} pixels")
        print(f"  • Min Confidence: {self.settings['min_confidence']:.2f} (Lower = MORE sensitive)")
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

            # Detect black outlined triangles
            detections = self.detect_black_outlines(frame)
            self.stats['detections'] += len(detections)

            # Draw detections
            display = frame.copy()

            # Show edge view in corner (like your original working version)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, self.settings['canny_threshold1'],
                              self.settings['canny_threshold2'])
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            edges_small = cv2.resize(edges_colored, (320, 240))
            display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

            for det in detections:
                x, y, w, h = cv2.boundingRect(det['contour'])

                # Green for high confidence, yellow for medium
                if det['confidence'] > 0.9:
                    color = (0, 255, 0)  # Green
                else:
                    color = (0, 255, 255)  # Yellow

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

            # Show sensitivity info
            sensitivity_text = f"Sensitivity: {self.settings['min_confidence']:.2f} (Lower = More)"
            cv2.putText(display, sensitivity_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Show controls
            cv2.putText(display, "+ / - to adjust | r to reset", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Fixed Black Outline Detector', display)

            # Handle keys - FIXED SENSITIVITY CONTROLS
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, display)
                print(f"📸 Saved: {filename}")
            elif key == ord('+') or key == ord('='):
                # INCREASE sensitivity = LOWER min_confidence
                self.settings['min_confidence'] = max(0.3, self.settings['min_confidence'] - 0.05)
                print(f"🔧 Sensitivity INCREASED (min confidence: {self.settings['min_confidence']:.2f})")
            elif key == ord('-') or key == ord('_'):
                # DECREASE sensitivity = RAISE min_confidence
                self.settings['min_confidence'] = min(1.0, self.settings['min_confidence'] + 0.05)
                print(f"🔧 Sensitivity DECREASED (min confidence: {self.settings['min_confidence']:.2f})")
            elif key == ord('r'):
                # Reset to default
                self.settings['min_confidence'] = 0.6
                self.settings['min_area'] = 300
                print("🔧 Settings reset to default")

        cap.release()
        cv2.destroyAllWindows()

        print("\n📊 Session Stats:")
        print(f"   Frames: {self.stats['frames_processed']}")
        print(f"   Detections: {self.stats['detections']}")
        print("=" * 70)


if __name__ == "__main__":
    detector = FixedTriangleDetector()
    detector.run()