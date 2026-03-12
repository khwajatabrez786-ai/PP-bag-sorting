# shape_detector_with_counter.py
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


class ShapeDetectorWithCounter:
    """
    WORKING shape detector (same as ultimate_shape_detector.py)
    + HORIZONTAL LINE COUNTER!
    """

    def __init__(self):
        # Initialize all validators
        self.triangle_validator = GeometricTriangleValidator()
        self.circle_validator = CircleValidator()
        self.square_validator = SquareValidator()

        print("\n" + "=" * 70)
        print("🔷 SHAPE DETECTOR WITH HORIZONTAL LINE COUNTER 🔶")
        print("=" * 70)
        print("🔺 Triangles → GREEN")
        print("⭕ Circles   → YELLOW")
        print("🟦 Squares   → BLUE")
        print("\n📏 Horizontal line at Y = 360")
        print("📊 Counters increase when shapes cross the line!")
        print("=" * 70)

        # Settings (same as working version)
        self.settings = {
            'min_area': 500,
            'max_area': 50000,
            'canny_threshold1': 70,
            'canny_threshold2': 180,
            'min_confidence': 0.7,
            'black_intensity': 60,
            'blur_amount': 5,
        }

        # FIXED HORIZONTAL LINE POSITION
        self.line_y = 360

        # COUNTERS for each shape
        self.counters = {
            'triangles': 0,
            'circles': 0,
            'squares': 0
        }

        # Track each shape's position to detect crossings
        self.tracked_shapes = {}  # id -> {'side': 'above'/'below', 'counted': False}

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
        """Listen for commands in terminal"""
        while self.running:
            cmd = input("\n📝 Command (q=quit, r=reset, +=sens, -=sens): ").strip().lower()

            if cmd == 'q':
                self.running = False
                break
            elif cmd == 'r':
                self.counters = {'triangles': 0, 'circles': 0, 'squares': 0}
                self.tracked_shapes = {}
                print("🧹 Counters reset!")
            elif cmd == '+':
                self.settings['min_confidence'] = max(0.4, self.settings['min_confidence'] - 0.05)
                print(f"🔧 MORE sensitive (conf: {self.settings['min_confidence']:.2f})")
            elif cmd == '-':
                self.settings['min_confidence'] = min(0.95, self.settings['min_confidence'] + 0.05)
                print(f"🔧 LESS sensitive (conf: {self.settings['min_confidence']:.2f})")

    def preprocess(self, frame):
        """Same preprocessing as working version"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.settings['blur_amount'],
                                          self.settings['blur_amount']), 0)

        # Edge detection
        edges = cv2.Canny(blurred, self.settings['canny_threshold1'],
                          self.settings['canny_threshold2'])

        # Black color detection
        _, black_mask = cv2.threshold(blurred, self.settings['black_intensity'],
                                      255, cv2.THRESH_BINARY_INV)

        return cv2.bitwise_or(edges, black_mask)

    def detect_all_shapes(self, frame):
        """Same detection as working version"""
        processed = self.preprocess(frame)
        contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = {
            'triangles': [],
            'circles': [],
            'squares': []
        }

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.settings['min_area'] or area > self.settings['max_area']:
                continue

            # Get centroid for tracking
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                continue

            # Generate a stable ID based on position
            shape_id = f"{cx // 30}_{cy // 30}"

            # Check for TRIANGLE
            tri_result = self.triangle_validator.validate_contour(contour)
            if tri_result.get('is_triangle', False) and tri_result['confidence'] >= self.settings['min_confidence']:
                detections['triangles'].append({
                    'contour': contour,
                    'confidence': tri_result['confidence'],
                    'type': 'triangle',
                    'id': f"tri_{shape_id}",
                    'centroid': (cx, cy),
                    'cy': cy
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
                    'id': f"sq_{shape_id}",
                    'centroid': (cx, cy),
                    'cy': cy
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
                    'id': f"ci_{shape_id}",
                    'centroid': (cx, cy),
                    'cy': cy
                })
                self.stats['circles'] += 1
                continue

        return detections

    def update_crossing_counters(self, detections):
        """
        Check if any shapes crossed the horizontal line
        Counter increases when shape moves from above to below or below to above
        """
        current_frame_ids = set()

        for shape_type in ['triangles', 'circles', 'squares']:
            for shape in detections[shape_type]:
                shape_id = shape['id']
                current_y = shape['cy']
                current_frame_ids.add(shape_id)

                # Determine which side of the line
                current_side = 'above' if current_y < self.line_y else 'below'

                if shape_id not in self.tracked_shapes:
                    # New shape - store its initial side
                    self.tracked_shapes[shape_id] = {
                        'type': shape_type,
                        'side': current_side,
                        'counted': False
                    }
                else:
                    # Existing shape - check for side change
                    prev_side = self.tracked_shapes[shape_id]['side']

                    if prev_side != current_side and not self.tracked_shapes[shape_id]['counted']:
                        # SHAPE CROSSED THE LINE!
                        self.counters[shape_type] += 1
                        self.tracked_shapes[shape_id]['counted'] = True
                        print(f"✅ {shape_type[:-1].title()} crossed! Total: {self.counters[shape_type]}")

                    # Update side
                    self.tracked_shapes[shape_id]['side'] = current_side

                    # Reset counted flag if shape has moved away from line
                    if self.tracked_shapes[shape_id]['counted'] and abs(current_y - self.line_y) > 50:
                        self.tracked_shapes[shape_id]['counted'] = False

        # Clean up shapes that are no longer in frame
        shapes_to_remove = []
        for shape_id in self.tracked_shapes:
            if shape_id not in current_frame_ids:
                shapes_to_remove.append(shape_id)

        for shape_id in shapes_to_remove:
            del self.tracked_shapes[shape_id]

    def draw_detections(self, frame, detections):
        """Same drawing as working version + counter table"""
        display = frame.copy()

        # Draw horizontal line
        cv2.line(display, (0, self.line_y), (display.shape[1], self.line_y),
                 (0, 0, 255), 3)
        cv2.putText(display, "COUNTING LINE", (10, self.line_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Draw triangles (GREEN)
        for det in detections['triangles']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 0), 2)
            cv2.putText(display, f"Triangle ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Draw circles (YELLOW)
        for det in detections['circles']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 255), 2)
            cv2.putText(display, f"Circle ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Draw squares (BLUE)
        for det in detections['squares']:
            x, y, w, h = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (255, 0, 0), 2)
            cv2.putText(display, f"Square ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Draw edge view in corner (optional)
        processed = self.preprocess(frame)
        edges_colored = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        edges_small = cv2.resize(edges_colored, (320, 240))
        display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

        # Draw COUNTER TABLE
        table_x = 50
        table_y = 50
        box_width = 200
        box_height = 160

        # Table background
        cv2.rectangle(display, (table_x, table_y),
                      (table_x + box_width, table_y + box_height),
                      (0, 0, 0), -1)
        cv2.rectangle(display, (table_x, table_y),
                      (table_x + box_width, table_y + box_height),
                      (255, 255, 255), 2)

        # Title
        cv2.putText(display, "CROSSINGS", (table_x + 50, table_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Triangle counter
        cv2.putText(display, f"🔺 {self.counters['triangles']}",
                    (table_x + 20, table_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Circle counter
        cv2.putText(display, f"⭕ {self.counters['circles']}",
                    (table_x + 20, table_y + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Square counter
        cv2.putText(display, f"🟦 {self.counters['squares']}",
                    (table_x + 20, table_y + 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Total
        total = sum(self.counters.values())
        cv2.putText(display, f"📊 {total}",
                    (table_x + 20, table_y + 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return display

    def run(self):
        """Main detection loop"""
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready! Detecting ALL shapes...")
        print("🔺 GREEN | ⭕ YELLOW | 🟦 BLUE")
        print("📏 Move shapes across the RED line to count!")
        print("📝 Type 'r' to reset counters, 'q' to quit\n")

        fps = 0
        fps_counter = 0
        fps_start = time.time()

        while self.running:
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

            # Detect all shapes
            detections = self.detect_all_shapes(frame)

            # Update crossing counters
            self.update_crossing_counters(detections)

            # Draw everything
            display = self.draw_detections(frame, detections)

            # Show FPS
            cv2.putText(display, f"FPS: {fps:.1f}",
                        (display.shape[1] - 150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('Shape Detector with Counter', display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.running = False

        # Final stats
        print("\n" + "=" * 60)
        print("📊 SESSION SUMMARY")
        print("=" * 60)
        print(f"Frames: {self.stats['frames']}")
        print(f"🔺 Triangles crossed: {self.counters['triangles']}")
        print(f"⭕ Circles crossed: {self.counters['circles']}")
        print(f"🟦 Squares crossed: {self.counters['squares']}")
        print(f"📈 TOTAL crossings: {sum(self.counters.values())}")
        print("=" * 60)


if __name__ == "__main__":
    detector = ShapeDetectorWithCounter()
    detector.run()