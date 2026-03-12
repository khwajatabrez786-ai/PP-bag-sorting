# ultimate_auto_square_detector.py
import os
import cv2
import numpy as np
import pickle
import time
import threading
from datetime import datetime
from square_utils.square_validator import SquareValidator
from square_utils.square_data_manager import SquareDataManager
from square_utils.square_auto_labeler import SquareAutoLabeler
from square_utils.square_visualizer import SquareVisualizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class UltimateAutoSquareDetector:
    """
    SQUARE DETECTOR - Complete system!
    - Generated images → AUTO mode
    - Camera captures → MANUAL mode (you label)
    """

    def __init__(self):
        self.validator = SquareValidator()
        self.data_manager = SquareDataManager()
        self.auto_labeler = SquareAutoLabeler()
        self.visualizer = SquareVisualizer()
        self.model = None
        self.running = True
        self.last_frame = None

        # Load existing model
        model_path = "square_models/square_model_latest.pkl"
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ Loaded existing square model")

        print("✅ Square validator ready")
        print(f"📊 Current square dataset: {len(self.data_manager.X)} samples")

        # Settings
        self.settings = {
            'min_area': 500,
            'max_area': 50000,
            'canny_threshold1': 70,
            'canny_threshold2': 180,
            'min_confidence': 0.7,
            'black_intensity': 60,
            'blur_amount': 5,
        }

        self.stats = {
            'detections': 0,
            'frames': 0,
            'captured_this_session': 0,
            'trained_this_session': 0,
            'uploaded_this_session': 0
        }

        # Start command thread
        self.command_thread = threading.Thread(target=self.command_listener)
        self.command_thread.daemon = True
        self.command_thread.start()

    def command_listener(self):
        """Listen for commands in terminal"""
        while self.running:
            cmd = input("\n📝 Enter command: ").strip().lower()

            if cmd == 'ug':  # UPLOAD GENERATED images (AUTO mode)
                self.upload_generated_images()
            elif cmd == 't':
                self.retrain_model()
            elif cmd == '+':
                self.settings['min_confidence'] = max(0.4, self.settings['min_confidence'] - 0.05)
                print(f"🔧 MORE sensitive (conf: {self.settings['min_confidence']:.2f})")
            elif cmd == '-':
                self.settings['min_confidence'] = min(0.95, self.settings['min_confidence'] + 0.05)
                print(f"🔧 LESS sensitive (conf: {self.settings['min_confidence']:.2f})")
            elif cmd == 'q':
                self.running = False
                print("👋 Quitting...")
                break
            elif cmd == 'help':
                self.print_help()

    def print_help(self):
        """Print help menu"""
        print("\n" + "=" * 60)
        print("📋 SQUARE DETECTOR COMMANDS:")
        print("=" * 60)
        print("📤 UPLOAD GENERATED IMAGES (AUTO mode):")
        print("  • 'ug' - System auto-labels and adds ALL generated images")
        print("\n📸 CAMERA CAPTURE (MANUAL mode):")
        print("  • Press 'c' in CAMERA WINDOW to capture")
        print("  • Then choose: 'y' = square, 'n' = not square")
        print("\n🎯 TRAINING:")
        print("  • 't' - TRAIN model")
        print("\n🔧 SENSITIVITY:")
        print("  • '+' - MORE sensitive")
        print("  • '-' - LESS sensitive")
        print("\n❌ OTHER:")
        print("  • 'q' - QUIT")
        print("  • 'help' - Show this menu")
        print("=" * 60)

    def upload_generated_images(self):
        """AUTO mode for GENERATED images - system does everything"""
        print("\n" + "=" * 60)
        print("🤖 AUTO MODE: Processing GENERATED square images")
        print("=" * 60)

        upload_folder = "square_data/raw/uploaded"
        if not os.path.exists(upload_folder):
            print(f"❌ Upload folder not found: {upload_folder}")
            return

        image_files = [f for f in os.listdir(upload_folder)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        print(f"\n📂 Found {len(image_files)} generated images")

        if len(image_files) == 0:
            print("❌ No images to upload")
            return

        # Auto-label all images
        print("\n🏷️ Auto-labeling images...")
        self.auto_labeler.label_batch(upload_folder, source='generated')

        # Add to dataset
        print("\n📚 Adding to square dataset...")
        squares_added = self.data_manager.add_labeled_folder(
            self.auto_labeler.labeled_squares, 'square'
        )
        non_added = self.data_manager.add_labeled_folder(
            self.auto_labeler.labeled_non, 'non_square'
        )

        print(f"\n✅ AUTO UPLOAD COMPLETE:")
        print(f"   Squares added: {squares_added}")
        print(f"   Non-squares added: {non_added}")
        print(f"   Total square dataset: {len(self.data_manager.X)} samples")

        self.stats['uploaded_this_session'] += (squares_added + non_added)

        # Ask if user wants to train now
        train_now = input("\n🔄 Train model now? (y/n): ").strip().lower()
        if train_now == 'y':
            self.retrain_model()

    def manual_capture(self, frame):
        """MANUAL mode for camera captures - YOU choose the label"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"square_data/raw/captured/capture_{timestamp}.jpg"
        cv2.imwrite(filename, frame)

        print(f"\n📸 Captured image: capture_{timestamp}.jpg")

        # Show the captured image
        cv2.imshow('Captured Image - Is this a SQUARE?', frame)
        cv2.waitKey(1)

        # Ask user for label
        while True:
            choice = input("Is this a SQUARE? (y=yes, n=no, s=skip): ").strip().lower()

            if choice == 'y':
                # Add as square
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    if self.data_manager.add_square(filename, contour):
                        print(f"✅ Added as SQUARE")
                        self.stats['captured_this_session'] += 1
                break

            elif choice == 'n':
                # Add as non-square
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    if self.data_manager.add_non_square(filename, contour):
                        print(f"⭕ Added as NOT SQUARE")
                        self.stats['captured_this_session'] += 1
                break

            elif choice == 's':
                print(f"⏭️ Capture skipped")
                break
            else:
                print("❌ Invalid choice. Enter y, n, or s")

        cv2.destroyWindow('Captured Image - Is this a SQUARE?')

    def detect_black_squares(self, frame):
        """Detect black outlined squares"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.settings['blur_amount'],
                                          self.settings['blur_amount']), 0)

        # Edge detection
        edges = cv2.Canny(blurred, self.settings['canny_threshold1'],
                          self.settings['canny_threshold2'])

        # Black color detection
        _, black_mask = cv2.threshold(blurred, self.settings['black_intensity'],
                                      255, cv2.THRESH_BINARY_INV)

        combined = cv2.bitwise_or(edges, black_mask)

        # Find contours
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        detections = []

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.settings['min_area']:
                continue
            if area > self.settings['max_area']:
                continue

            # Validate as square
            result = self.validator.validate_contour(contour)

            if result.get('is_square', False):
                confidence = result.get('confidence', 0)

                if confidence >= self.settings['min_confidence']:
                    detections.append({
                        'contour': contour,
                        'confidence': confidence,
                        'type': 'square',
                        'vertices': result.get('vertices', 0),
                        'rules_passed': result.get('rules_passed', [])
                    })

        return detections

    def retrain_model(self):
        """Retrain square model"""
        print("\n" + "=" * 60)
        print("🔄 RETRAINING SQUARE MODEL...")
        print("=" * 60)

        X, y = self.data_manager.get_training_data()

        if len(X) < 10:
            print("❌ Need at least 10 samples to train")
            return

        print(f"📊 Training with {len(X)} samples")
        print(f"   Squares: {sum(y == 1)}")
        print(f"   Non-squares: {sum(y == 0)}")

        new_model = RandomForestClassifier(n_estimators=200, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        new_model.fit(X_train, y_train)

        accuracy = new_model.score(X_test, y_test)
        print(f"✅ Square model accuracy: {accuracy * 100:.2f}%")

        os.makedirs("square_models", exist_ok=True)
        with open('square_models/square_model_latest.pkl', 'wb') as f:
            pickle.dump(new_model, f)

        self.model = new_model
        self.stats['trained_this_session'] += 1
        print("💾 Square model saved!")

    def run(self):
        """Main square detection loop"""
        print("\n" + "=" * 70)
        print("🟦 ULTIMATE AUTO SQUARE DETECTOR")
        print("=" * 70)
        self.print_help()

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready!")
        print("👉 Press 'c' in CAMERA WINDOW to capture")
        print("👉 Type 'ug' in TERMINAL to upload generated images\n")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            self.last_frame = frame.copy()
            self.stats['frames'] += 1

            # Detect squares
            detections = self.detect_black_squares(frame)
            self.stats['detections'] += len(detections)

            # Draw detections
            display = frame.copy()

            # Show edge view
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, self.settings['canny_threshold1'],
                              self.settings['canny_threshold2'])
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            edges_small = cv2.resize(edges_colored, (320, 240))
            display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

            for det in detections:
                x, y, w, h = cv2.boundingRect(det['contour'])

                # Blue for squares
                color = (255, 0, 0)

                cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
                cv2.drawContours(display, [det['contour']], -1, color, 3)

                cv2.putText(display, f"Square ({det['confidence']:.2f})",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Show stats
            cv2.putText(display, f"🟦 Squares: {len(detections)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            cv2.putText(display, f"Dataset: {len(self.data_manager.X)} samples",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.putText(display, "Press 'c' to CAPTURE | Type 'ug' for auto-upload",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Ultimate Auto Square Detector', display)

            # Handle camera window keys
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('c'):
                self.manual_capture(frame)

        cap.release()
        cv2.destroyAllWindows()
        self.running = False

        print("\n" + "=" * 60)
        print("📊 SQUARE SESSION SUMMARY")
        print("=" * 60)
        print(f"Frames: {self.stats['frames']}")
        print(f"Squares detected: {self.stats['detections']}")
        print(f"Captured: {self.stats['captured_this_session']}")
        print(f"Uploaded: {self.stats['uploaded_this_session']}")
        print(f"Trained: {self.stats['trained_this_session']}")
        print(f"Final square dataset: {len(self.data_manager.X)} samples")
        print("=" * 60)


if __name__ == "__main__":
    detector = UltimateAutoSquareDetector()
    detector.run()