# ultimate_shape_detector.py
import os
import cv2
import numpy as np
import pickle
import time
import threading
from datetime import datetime

# Triangle imports
from utils.geometric_validator import GeometricTriangleValidator
from utils.data_manager import DataManager as TriangleDataManager

# Circle imports
from circle_utils.circle_validator import CircleValidator
from circle_utils.circle_data_manager import CircleDataManager

# Square imports
from square_utils.square_validator import SquareValidator
from square_utils.square_data_manager import SquareDataManager


class UltimateShapeDetector:
    """
    WORKING shape detector with STRICT triangle validation
    """

    def __init__(self):
        # Initialize all validators
        self.triangle_validator = GeometricTriangleValidator()
        self.circle_validator = CircleValidator()
        self.square_validator = SquareValidator()

        print("\n" + "=" * 70)
        print("🔷 ULTIMATE SHAPE DETECTOR (FIXED TRIANGLE) 🔶")
        print("=" * 70)
        print("🔺 Triangles → GREEN (strict mode)")
        print("⭕ Circles   → YELLOW")
        print("🟦 Squares   → BLUE")
        print("=" * 70)

        # Settings
        self.settings = {
            'min_area': 800,
            'max_area': 50000,
            'canny_threshold1': 70,
            'canny_threshold2': 180,
            'min_confidence': 0.65,
            'black_intensity': 60,
            'blur_amount': 5,
        }

        self.stats = {
            'triangles': 0,
            'circles': 0,
            'squares': 0,
            'frames': 0
        }

        self.running = True

        # Start command thread
        self.command_thread = threading.Thread(target=self.command_listener)
        self.command_thread.daemon = True
        self.command_thread.start()

    def command_listener(self):
        while self.running:
            cmd = input("\n📝 Command (q=quit, +=sens, -=sens): ").strip().lower()
            if cmd == 'q':
                self.running = False
                break
            elif cmd == '+':
                self.settings['min_confidence'] = max(0.4, self.settings['min_confidence'] - 0.05)
                print(f"🔧 MORE sensitive (conf: {self.settings['min_confidence']:.2f})")
            elif cmd == '-':
                self.settings['min_confidence'] = min(0.95, self.settings['min_confidence'] + 0.05)
                print(f"🔧 LESS sensitive (conf: {self.settings['min_confidence']:.2f})")

    def preprocess(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.settings['blur_amount'],
                                          self.settings['blur_amount']), 0)
        edges = cv2.Canny(blurred, self.settings['canny_threshold1'],
                          self.settings['canny_threshold2'])
        _, black_mask = cv2.threshold(blurred, self.settings['black_intensity'],
                                      255, cv2.THRESH_BINARY_INV)
        return cv2.bitwise_or(edges, black_mask)

    def detect_all_shapes(self, frame):
        processed = self.preprocess(frame)
        contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = {'triangles': [], 'circles': [], 'squares': []}

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.settings['min_area'] or area > self.settings['max_area']:
                continue

            # Get centroid
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                continue

            # Check for TRIANGLE - STRICT mode
            tri_result = self.triangle_validator.validate_contour(contour)
            if tri_result.get('is_triangle', False) and tri_result[
                'confidence'] >= 0.7:  # Higher threshold for triangles
                # Extra check - reject if too small or weird shape
                if area < 1500:  # Larger minimum for triangles
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                aspect = w / h if h > 0 else 0
                if 0.5 < aspect < 2.0:  # Reasonable proportions
                    detections['triangles'].append({
                        'contour': contour,
                        'confidence': tri_result['confidence'],
                        'type': 'triangle',
                        'id': f"tri_{cx // 30}_{cy // 30}",
                        'centroid': (cx, cy),
                        'cy': cy,
                        'area': area
                    })
                    self.stats['triangles'] += 1
                continue

            # Check for SQUARE
            square_result = self.square_validator.validate_contour(contour)
            if square_result.get('is_square', False) and square_result['confidence'] >= self.settings['min_confidence']:
                detections['squares'].append({
                    'contour': contour,
                    'confidence': square_result['confidence'],
                    'type': 'square',
                    'id': f"sq_{cx // 30}_{cy // 30}",
                    'centroid': (cx, cy),
                    'cy': cy,
                    'area': area
                })
                self.stats['squares'] += 1
                continue

            # Check for CIRCLE
            circle_result = self.circle_validator.validate_contour(contour)
            if circle_result.get('is_circle', False) and circle_result['confidence'] >= self.settings['min_confidence']:
                detections['circles'].append({
                    'contour': contour,
                    'confidence': circle_result['confidence'],
                    'type': 'circle',
                    'id': f"ci_{cx // 30}_{cy // 30}",
                    'centroid': (cx, cy),
                    'cy': cy,
                    'area': area
                })
                self.stats['circles'] += 1
                continue

        return detections

    def draw_detections(self, frame, detections):
        display = frame.copy()

        # Draw triangles (GREEN) - with extra visibility
        for det in detections['triangles']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 0), 2)
            cv2.putText(display, f"TRIANGLE ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Draw circles (YELLOW)
        for det in detections['circles']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 255), 2)
            cv2.putText(display, f"CIRCLE ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Draw squares (BLUE)
        for det in detections['squares']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (255, 0, 0), 2)
            cv2.putText(display, f"SQUARE ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Draw edge view in corner
        processed = self.preprocess(frame)
        edges_colored = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        edges_small = cv2.resize(edges_colored, (320, 240))
        display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

        # Show stats
        cv2.putText(display,
                    f"🔺:{len(detections['triangles'])}  ⭕:{len(detections['circles'])}  🟦:{len(detections['squares'])}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(display, f"Frame: {self.stats['frames']}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return display

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready!")
        print("🔺 Triangles (GREEN) - STRICT mode - should NOT detect walls")
        print("📝 Commands: q=quit, +=more sens, -=less sens\n")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            self.stats['frames'] += 1

            # Detect all shapes
            detections = self.detect_all_shapes(frame)

            # Draw everything
            display = self.draw_detections(frame, detections)

            cv2.imshow('Ultimate Shape Detector', display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.running = False

        print("\n" + "=" * 60)
        print("📊 SESSION SUMMARY")
        print("=" * 60)
        print(f"Frames: {self.stats['frames']}")
        print(f"🔺 Triangles detected: {self.stats['triangles']}")
        print(f"⭕ Circles detected: {self.stats['circles']}")
        print(f"🟦 Squares detected: {self.stats['squares']}")
        print("=" * 60)


if __name__ == "__main__":
    detector = UltimateShapeDetector()
    detector.run()