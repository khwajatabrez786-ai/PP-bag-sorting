# ultimate_auto_triangle_detector.py
import os
import cv2
import numpy as np
import pickle
import time
from datetime import datetime
from utils.geometric_validator import GeometricTriangleValidator
from utils.data_manager import DataManager
from utils.auto_labeler import AutoLabeler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class UltimateAutoDetector:
    """
    ONE COMMAND does everything:
    - Less noisy detection (like fixed detector)
    - Shows live detection
    - Press 'c' → captures, labels, adds to dataset instantly
    - Press 't' → retrains model with all new images
    - Shows real-time stats
    """

    def __init__(self):
        self.validator = GeometricTriangleValidator()
        self.data_manager = DataManager()
        self.auto_labeler = AutoLabeler()
        self.model = None

        # Load existing model if available
        model_path = "models/model_latest.pkl"
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ Loaded existing model")

        print("✅ Geometric validator ready")

        # IMPROVED SETTINGS - Less noisy (from fixed detector)
        self.settings = {
            'min_area': 500,  # Increased to ignore small noise
            'max_area': 50000,
            'canny_threshold1': 70,  # Higher = less sensitive to noise
            'canny_threshold2': 180,  # Higher = less sensitive to noise
            'min_confidence': 0.7,  # Higher = fewer false positives
            'black_intensity': 60,  # How dark "black" should be
            'blur_amount': 5,  # Light blur to reduce noise
        }

        self.stats = {
            'detections': 0,
            'frames': 0,
            'captured_this_session': 0,
            'trained_this_session': 0
        }

        # Create folders
        os.makedirs("manual_captures", exist_ok=True)

    def reduce_noise(self, frame):
        """Light noise reduction - keeps edges clear (from fixed detector)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Light blur to remove sensor noise but keep edges
        blurred = cv2.GaussianBlur(gray, (self.settings['blur_amount'],
                                          self.settings['blur_amount']), 0)
        return blurred

    def detect_black_outlines(self, frame):
        """
        Improved detection with better noise filtering (from fixed detector)
        """
        # Light noise reduction first
        processed = self.reduce_noise(frame)

        # Method 1: Edge detection with higher thresholds (less noise)
        edges = cv2.Canny(processed, self.settings['canny_threshold1'],
                          self.settings['canny_threshold2'])

        # Method 2: Black color detection
        _, black_mask = cv2.threshold(processed, self.settings['black_intensity'],
                                      255, cv2.THRESH_BINARY_INV)

        # Combine both methods
        combined = cv2.bitwise_or(edges, black_mask)

        # Find contours
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        detections = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # STRICT area filtering
            if area < self.settings['min_area']:
                continue
            if area > self.settings['max_area']:
                continue

            # Additional filter: reject very elongated shapes
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
            if aspect_ratio > 3:  # Too elongated - probably not a triangle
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

                    # Apply confidence threshold
                    if confidence >= self.settings['min_confidence']:
                        detections.append({
                            'contour': contour,
                            'approx': approx,
                            'confidence': confidence,
                            'type': result.get('type', 'Triangle'),
                            'area': area
                        })

        return detections

    def capture_and_add(self, frame):
        """CAPTURE current frame and ADD to dataset instantly"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"manual_captures/capture_{timestamp}.jpg"

        # Save image
        cv2.imwrite(filename, frame)

        # Auto-label it
        label, confidence, _ = self.auto_labeler.label_image(filename, source='manual_capture')

        if label == 'triangle':
            # Add to dataset using DataManager
            img = cv2.imread(filename)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                contour = max(contours, key=cv2.contourArea)
                self.data_manager.add_triangle(filename, contour)
                print(f"\n✅ CAPTURED & ADDED: Triangle (conf: {confidence:.2f})")
                print(f"📊 Dataset now: {len(self.data_manager.X)} samples")
                self.stats['captured_this_session'] += 1
                return True
        else:
            print(f"\n⭕ Captured but not a triangle (conf: {confidence:.2f})")
            # Still add as non-triangle for training
            img = cv2.imread(filename)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                self.data_manager.add_non_triangle(filename, contour)
                print(f"📊 Dataset now: {len(self.data_manager.X)} samples")
                self.stats['captured_this_session'] += 1

        return False

    def retrain_model(self):
        """RETRAIN model with all accumulated data"""
        print("\n" + "=" * 60)
        print("🔄 RETRAINING MODEL...")
        print("=" * 60)

        X, y = self.data_manager.get_training_data()

        if len(X) < 10:
            print("❌ Need at least 10 samples to train")
            return

        print(f"📊 Training with {len(X)} samples")
        print(f"   Triangles: {sum(y == 1)}")
        print(f"   Non-triangles: {sum(y == 0)}")

        # Train new model
        new_model = RandomForestClassifier(n_estimators=200, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        new_model.fit(X_train, y_train)

        # Evaluate
        accuracy = new_model.score(X_test, y_test)
        print(f"✅ New model accuracy: {accuracy * 100:.2f}%")

        # Save model
        with open('models/model_latest.pkl', 'wb') as f:
            pickle.dump(new_model, f)

        self.model = new_model
        self.stats['trained_this_session'] += 1
        print("💾 Model saved!")

    def run(self):
        """ONE COMMAND to rule them all!"""
        print("\n" + "=" * 70)
        print("🤖 ULTIMATE AUTO-TRAINING DETECTOR")
        print("=" * 70)
        print("\n🎮 CONTROLS:")
        print("  • 'c' - CAPTURE current frame → auto-labels & adds to dataset")
        print("  • 't' - RETRAIN model with all new images")
        print("  • '+' - MORE sensitive (lower confidence)")
        print("  • '-' - LESS sensitive (higher confidence)")
        print("  • 'r' - Reset to default settings")
        print("  • 's' - Save screenshot (without adding to dataset)")
        print("  • 'q' - Quit")
        print("\n📊 Live stats will show:")
        print("  • Current detections")
        print("  • Dataset size")
        print("  • Captures this session")
        print("=" * 70)

        # Initialize camera
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready! Press 'c' to capture, 't' to train...\n")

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

            self.stats['frames'] += 1

            # Detect triangles (using improved method)
            detections = self.detect_black_outlines(frame)
            self.stats['detections'] += len(detections)

            # Draw detections
            display = frame.copy()

            # Show processed view in corner (for debugging)
            processed = self.reduce_noise(frame)
            edges = cv2.Canny(processed, self.settings['canny_threshold1'],
                              self.settings['canny_threshold2'])
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            edges_small = cv2.resize(edges_colored, (320, 240))
            display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

            for det in detections:
                x, y, w, h = cv2.boundingRect(det['contour'])

                # Green only for high confidence
                color = (0, 255, 0)  # Green

                # Draw bounding box and triangle
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
                cv2.drawContours(display, [det['approx']], -1, color, 3)

                # Label
                label = f"Triangle ({det['confidence']:.2f})"
                cv2.putText(display, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Show LIVE STATS
            cv2.putText(display, f"Triangles now: {len(detections)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(display, f"Dataset: {len(self.data_manager.X)} samples", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.putText(display, f"Captured: {self.stats['captured_this_session']}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.putText(display, f"Confidence: {self.settings['min_confidence']:.2f}", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.putText(display, "c:capture | t:train | +/-:sens | r:reset | q:quit", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

            cv2.imshow('Ultimate Auto-Training Detector', display)

            # Handle keys
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('c'):
                # CAPTURE and ADD to dataset
                self.capture_and_add(frame)
            elif key == ord('t'):
                # RETRAIN model
                self.retrain_model()
            elif key == ord('+') or key == ord('='):
                # MORE sensitive = LOWER confidence threshold
                self.settings['min_confidence'] = max(0.4, self.settings['min_confidence'] - 0.05)
                print(f"🔧 MORE sensitive (conf: {self.settings['min_confidence']:.2f})")
            elif key == ord('-') or key == ord('_'):
                # LESS sensitive = HIGHER confidence threshold
                self.settings['min_confidence'] = min(0.95, self.settings['min_confidence'] + 0.05)
                print(f"🔧 LESS sensitive (conf: {self.settings['min_confidence']:.2f})")
            elif key == ord('r'):
                # Reset to default
                self.settings['min_confidence'] = 0.7
                self.settings['min_area'] = 500
                self.settings['canny_threshold1'] = 70
                self.settings['canny_threshold2'] = 180
                self.settings['blur_amount'] = 5
                print("🔧 Settings reset to default")
            elif key == ord('s'):
                # Just save screenshot (don't add to dataset)
                filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, display)
                print(f"📸 Screenshot saved: {filename}")

        cap.release()
        cv2.destroyAllWindows()

        # Session summary
        print("\n" + "=" * 60)
        print("📊 SESSION SUMMARY")
        print("=" * 60)
        print(f"Frames processed: {self.stats['frames']}")
        print(f"Total detections: {self.stats['detections']}")
        print(f"Images captured: {self.stats['captured_this_session']}")
        print(f"Models trained: {self.stats['trained_this_session']}")
        print(f"Final dataset: {len(self.data_manager.X)} samples")
        print("=" * 60)


if __name__ == "__main__":
    detector = UltimateAutoDetector()
    detector.run()