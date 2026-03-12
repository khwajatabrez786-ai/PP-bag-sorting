# ultimate_shape_detector_with_counter.py
import os
import cv2
import numpy as np
import pickle
import time
import threading
from datetime import datetime

# Triangle imports
from utils.geometric_validator import GeometricTriangleValidator

# Circle imports
from circle_utils.circle_validator import CircleValidator

# Square imports
from square_utils.square_validator import SquareValidator


class UltimateShapeDetectorWithCounter:
    """
    ULTRA-STABLE shape detector with counter
    - Triangles now have STABLE IDs for reliable counting
    """

    def __init__(self):
        # Initialize all validators
        self.triangle_validator = GeometricTriangleValidator()
        self.circle_validator = CircleValidator()
        self.square_validator = SquareValidator()

        print("\n" + "=" * 70)
        print("🔷 ULTIMATE SHAPE DETECTOR WITH COUNTER 🔶")
        print("=" * 70)
        print("🔺 Triangles → GREEN (STABLE TRACKING)")
        print("⭕ Circles   → YELLOW")
        print("🟦 Squares   → BLUE")
        print("\n📏 HORIZONTAL LINE at Y=360")
        print("📊 Counter increases when ANY shape crosses the line!")
        print("=" * 70)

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

        # FIXED horizontal line position
        self.line_y = 360

        # COUNTERS for each shape
        self.counters = {
            'Triangles': 0,
            'Circles': 0,
            'Squares': 0
        }

        # Track shapes with STABLE IDs
        self.tracked_shapes = {}  # id -> {'side': str, 'last_y': int, 'type': str}

        self.stats = {
            'triangles': 0,
            'circles': 0,
            'squares': 0,
            'frames': 0
        }

        self.running = True

        # Command thread
        self.command_thread = threading.Thread(target=self.command_listener)
        self.command_thread.daemon = True
        self.command_thread.start()

    def command_listener(self):
        while self.running:
            cmd = input("\n📝 Command (q=quit, r=reset, +=sens, -=sens): ").strip().lower()
            if cmd == 'q':
                self.running = False
                break
            elif cmd == 'r':
                self.counters = {'Triangles': 0, 'Circles': 0, 'Squares': 0}
                self.tracked_shapes.clear()
                print("🧹 Counters reset!")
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

            # Check for TRIANGLE
            tri_result = self.triangle_validator.validate_contour(contour)
            if tri_result.get('is_triangle', False) and tri_result['confidence'] >= 0.65:
                if area > 1000:
                    detections['triangles'].append({
                        'contour': contour,
                        'confidence': tri_result['confidence'],
                        'type': 'triangle',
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
                    'centroid': (cx, cy),
                    'cy': cy,
                    'area': area
                })
                self.stats['circles'] += 1
                continue

        return detections

    def update_crossing_counters(self, detections):
        """
        ULTRA-STABLE tracking with larger grouping for triangles
        """
        current_shapes = {}

        # Process triangles with VERY stable IDs (150 pixel grouping)
        for shape in detections['triangles']:
            x, y = shape['centroid']
            # Use LARGE grouping for stability
            stable_id = f"tri_{x // 150}_{y // 150}"

            current_shapes[stable_id] = {
                'type': 'Triangles',
                'y': y,
                'x': x,
                'side': 'above' if y < self.line_y else 'below',
                'contour': shape['contour']
            }

        # Process circles (100 pixel grouping - working well)
        for shape in detections['circles']:
            x, y = shape['centroid']
            stable_id = f"cir_{x // 100}_{y // 100}"
            current_shapes[stable_id] = {
                'type': 'Circles',
                'y': y,
                'x': x,
                'side': 'above' if y < self.line_y else 'below',
                'contour': shape['contour']
            }

        # Process squares (100 pixel grouping - working well)
        for shape in detections['squares']:
            x, y = shape['centroid']
            stable_id = f"sq_{x // 100}_{y // 100}"
            current_shapes[stable_id] = {
                'type': 'Squares',
                'y': y,
                'x': x,
                'side': 'above' if y < self.line_y else 'below',
                'contour': shape['contour']
            }

        # Check for crossings
        for shape_id, shape_data in current_shapes.items():
            if shape_id in self.tracked_shapes:
                prev_data = self.tracked_shapes[shape_id]
                prev_side = prev_data['side']
                curr_side = shape_data['side']

                if prev_side != curr_side:
                    # CROSSING DETECTED!
                    shape_type = shape_data['type']
                    self.counters[shape_type] += 1
                    print(f"✅ {shape_type} CROSSED! Total: {self.counters[shape_type]}")

            # Always update tracking
            self.tracked_shapes[shape_id] = {
                'side': shape_data['side'],
                'last_y': shape_data['y'],
                'type': shape_data['type']
            }

        # Clean up old shapes every 50 frames
        if self.stats['frames'] % 50 == 0:
            # Keep only shapes seen in current frame
            self.tracked_shapes = {k: v for k, v in self.tracked_shapes.items()
                                   if k in current_shapes}

    def draw_detections(self, frame, detections):
        display = frame.copy()
        h, w = display.shape[:2]

        # Draw horizontal line
        cv2.line(display, (0, self.line_y), (w, self.line_y), (0, 0, 255), 3)
        cv2.putText(display, "COUNT LINE", (10, self.line_y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Draw triangles (GREEN)
        for det in detections['triangles']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 0), 2)
            cv2.putText(display, f"TRIANGLE", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw circles (YELLOW)
        for det in detections['circles']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 255), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 255), 2)
            cv2.putText(display, f"CIRCLE", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Draw squares (BLUE)
        for det in detections['squares']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (255, 0, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (255, 0, 0), 2)
            cv2.putText(display, f"SQUARE", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # Draw edge view in corner
        processed = self.preprocess(frame)
        edges_colored = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        edges_small = cv2.resize(edges_colored, (320, 240))
        display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

        # Draw COUNTER BOX
        box_x, box_y = w - 300, 30
        box_w, box_h = 280, 200

        cv2.rectangle(display, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 0, 0), -1)
        cv2.rectangle(display, (box_x, box_y), (box_x + box_w, box_y + box_h), (255, 255, 255), 2)

        cv2.putText(display, "LIVE COUNTER", (box_x + 70, box_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(display, f"Triangles: {self.counters['Triangles']}", (box_x + 20, box_y + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display, f"Circles: {self.counters['Circles']}", (box_x + 20, box_y + 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display, f"Squares: {self.counters['Squares']}", (box_x + 20, box_y + 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        total = sum(self.counters.values())
        cv2.putText(display, f"TOTAL: {total}", (box_x + 20, box_y + 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show tracking info
        cv2.putText(display, f"Tracking: {len(self.tracked_shapes)} shapes",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        return display

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready!")
        print("🔺 GREEN (STABLE TRACKING) | ⭕ YELLOW | 🟦 BLUE")
        print("📏 Move shapes across RED line to count!")
        print("📝 Commands: r=reset, q=quit, +=more sensitive, -=less sensitive\n")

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

            # Update crossing counters (IMPROVED TRACKING)
            self.update_crossing_counters(detections)

            # Draw everything
            display = self.draw_detections(frame, detections)

            # Show FPS
            cv2.putText(display, f"FPS: {fps:.1f} | Conf: {self.settings['min_confidence']:.2f}",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow('Ultimate Shape Detector with Counter', display)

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
        print("\n📊 FINAL COUNTS:")
        print(f"   Triangles crossed: {self.counters['Triangles']}")
        print(f"   Circles crossed: {self.counters['Circles']}")
        print(f"   Squares crossed: {self.counters['Squares']}")
        print("=" * 60)


if __name__ == "__main__":
    detector = UltimateShapeDetectorWithCounter()
    detector.run()