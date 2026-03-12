# ultimate_shape_detector_v2.py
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


class UltimateShapeDetectorV2:
    """
    VERSION 2.0 - B1, B2, B3 Edition
    - Triangles = B1 (GREEN)
    - Circles = B2 (YELLOW)
    - Squares = B3 (BLUE)
    - Only counts TOP to BOTTOM movement
    - Press 'r' in camera window to reset counters
    """

    def __init__(self):
        # Initialize all validators
        self.triangle_validator = GeometricTriangleValidator()
        self.circle_validator = CircleValidator()
        self.square_validator = SquareValidator()

        print("\n" + "=" * 70)
        print("🔷 ULTIMATE SHAPE DETECTOR V2.0 🔶")
        print("=" * 70)
        print("🔺 B1 (Triangles) → GREEN")
        print("⭕ B2 (Circles)   → YELLOW")
        print("🟦 B3 (Squares)   → BLUE")
        print("\n📏 HORIZONTAL LINE at Y=360")
        print("📊 COUNTING RULE: TOP → BOTTOM only")
        print("   (Bottom → Top movements are IGNORED)")
        print("\n🎮 CONTROLS:")
        print("   • Press 'r' in CAMERA WINDOW to RESET counters")
        print("   • Press 'q' in CAMERA WINDOW to QUIT")
        print("   • Type '+', '-' in TERMINAL for sensitivity")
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

        # COUNTERS for each shape (B1, B2, B3)
        self.counters = {
            'B1': 0,  # Triangles
            'B2': 0,  # Circles
            'B3': 0  # Squares
        }

        # Track shapes with direction history
        self.tracked_shapes = {}  # id -> {'side': str, 'last_y': int, 'type': str, 'crossing_direction': str}

        self.stats = {
            'triangles': 0,
            'circles': 0,
            'squares': 0,
            'frames': 0
        }

        self.running = True

        # Command thread for terminal commands
        self.command_thread = threading.Thread(target=self.command_listener)
        self.command_thread.daemon = True
        self.command_thread.start()

    def command_listener(self):
        """Listen for commands in terminal"""
        while self.running:
            cmd = input("\n📝 Terminal command (+=sens, -=sens): ").strip().lower()
            if cmd == '+':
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

            # Check for TRIANGLE (B1)
            tri_result = self.triangle_validator.validate_contour(contour)
            if tri_result.get('is_triangle', False) and tri_result['confidence'] >= 0.65:
                if area > 1000:
                    detections['triangles'].append({
                        'contour': contour,
                        'confidence': tri_result['confidence'],
                        'type': 'B1',  # Changed to B1
                        'centroid': (cx, cy),
                        'cy': cy,
                        'area': area
                    })
                    self.stats['triangles'] += 1
                continue

            # Check for SQUARE (B3)
            square_result = self.square_validator.validate_contour(contour)
            if square_result.get('is_square', False) and square_result['confidence'] >= self.settings['min_confidence']:
                detections['squares'].append({
                    'contour': contour,
                    'confidence': square_result['confidence'],
                    'type': 'B3',  # Changed to B3
                    'centroid': (cx, cy),
                    'cy': cy,
                    'area': area
                })
                self.stats['squares'] += 1
                continue

            # Check for CIRCLE (B2)
            circle_result = self.circle_validator.validate_contour(contour)
            if circle_result.get('is_circle', False) and circle_result['confidence'] >= self.settings['min_confidence']:
                detections['circles'].append({
                    'contour': contour,
                    'confidence': circle_result['confidence'],
                    'type': 'B2',  # Changed to B2
                    'centroid': (cx, cy),
                    'cy': cy,
                    'area': area
                })
                self.stats['circles'] += 1
                continue

        return detections

    def update_crossing_counters(self, detections):
        """
        NEW: Only counts TOP → BOTTOM movements
        """
        current_shapes = {}

        # Process triangles (B1) with stable IDs
        for shape in detections['triangles']:
            x, y = shape['centroid']
            stable_id = f"B1_{x // 150}_{y // 150}"  # B1 prefix

            current_shapes[stable_id] = {
                'type': 'B1',
                'y': y,
                'x': x,
                'side': 'above' if y < self.line_y else 'below',
                'contour': shape['contour']
            }

        # Process circles (B2)
        for shape in detections['circles']:
            x, y = shape['centroid']
            stable_id = f"B2_{x // 100}_{y // 100}"  # B2 prefix

            current_shapes[stable_id] = {
                'type': 'B2',
                'y': y,
                'x': x,
                'side': 'above' if y < self.line_y else 'below',
                'contour': shape['contour']
            }

        # Process squares (B3)
        for shape in detections['squares']:
            x, y = shape['centroid']
            stable_id = f"B3_{x // 100}_{y // 100}"  # B3 prefix

            current_shapes[stable_id] = {
                'type': 'B3',
                'y': y,
                'x': x,
                'side': 'above' if y < self.line_y else 'below',
                'contour': shape['contour']
            }

        # Check for TOP → BOTTOM crossings only
        for shape_id, shape_data in current_shapes.items():
            if shape_id in self.tracked_shapes:
                prev_data = self.tracked_shapes[shape_id]
                prev_side = prev_data['side']
                curr_side = shape_data['side']

                # ONLY COUNT if moving from ABOVE to BELOW (TOP → BOTTOM)
                if prev_side == 'above' and curr_side == 'below':
                    # CROSSING DETECTED - TOP TO BOTTOM!
                    shape_type = shape_data['type']
                    self.counters[shape_type] += 1
                    print(f"✅ {shape_type} crossed TOP→BOTTOM! Total: {self.counters[shape_type]}")

                # Update tracking
                self.tracked_shapes[shape_id] = {
                    'side': curr_side,
                    'last_y': shape_data['y'],
                    'type': shape_data['type']
                }
            else:
                # New shape
                self.tracked_shapes[shape_id] = {
                    'side': shape_data['side'],
                    'last_y': shape_data['y'],
                    'type': shape_data['type']
                }

        # Clean up old shapes every 50 frames
        if self.stats['frames'] % 50 == 0:
            self.tracked_shapes = {k: v for k, v in self.tracked_shapes.items()
                                   if k in current_shapes}

    def draw_detections(self, frame, detections):
        display = frame.copy()
        h, w = display.shape[:2]

        # Draw horizontal line
        cv2.line(display, (0, self.line_y), (w, self.line_y), (0, 0, 255), 3)
        cv2.putText(display, "COUNT LINE (TOP→BOTTOM only)", (10, self.line_y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Draw triangles (B1 - GREEN)
        for det in detections['triangles']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 0), 2)
            cv2.putText(display, f"B1", (x + 10, y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        # Draw circles (B2 - YELLOW)
        for det in detections['circles']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 255), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 255), 2)
            cv2.putText(display, f"B2", (x + 10, y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

        # Draw squares (B3 - BLUE)
        for det in detections['squares']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (255, 0, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (255, 0, 0), 2)
            cv2.putText(display, f"B3", (x + 10, y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 3)

        # Draw edge view in corner
        processed = self.preprocess(frame)
        edges_colored = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        edges_small = cv2.resize(edges_colored, (320, 240))
        display[10:250, display.shape[1] - 330:display.shape[1] - 10] = edges_small

        # Draw COUNTER BOX with B1, B2, B3 labels
        box_x, box_y = w - 300, 30
        box_w, box_h = 280, 200

        cv2.rectangle(display, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 0, 0), -1)
        cv2.rectangle(display, (box_x, box_y), (box_x + box_w, box_y + box_h), (255, 255, 255), 2)

        cv2.putText(display, "LIVE COUNTER (TOP→BOTTOM)", (box_x + 30, box_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.putText(display, f"B1: {self.counters['B1']}", (box_x + 20, box_y + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"B2: {self.counters['B2']}", (box_x + 20, box_y + 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display, f"B3: {self.counters['B3']}", (box_x + 20, box_y + 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        total = sum(self.counters.values())
        cv2.putText(display, f"TOTAL: {total}", (box_x + 20, box_y + 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show tracking info
        cv2.putText(display, f"Tracking: {len(self.tracked_shapes)} shapes",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        # Add control hints on screen
        cv2.putText(display, "Press 'r' to RESET | 'q' to QUIT",
                    (10, display.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Add rule reminder
        cv2.putText(display, "RULE: Only TOP→BOTTOM counts",
                    (10, display.shape[0] - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return display

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready!")
        print("🔺 B1 (GREEN) | ⭕ B2 (YELLOW) | 🟦 B3 (BLUE)")
        print("📏 Move shapes from TOP to BOTTOM across RED line to count!")
        print("❌ Bottom to Top movements are IGNORED")
        print("\n🎮 CAMERA WINDOW CONTROLS:")
        print("   • Press 'r' in camera window to RESET counters")
        print("   • Press 'q' in camera window to QUIT")
        print("📝 Terminal commands: +=sens, -=sens\n")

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

            # Update crossing counters (TOP→BOTTOM only)
            self.update_crossing_counters(detections)

            # Draw everything
            display = self.draw_detections(frame, detections)

            # Show FPS
            cv2.putText(display, f"FPS: {fps:.1f} | Conf: {self.settings['min_confidence']:.2f}",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow('Ultimate Shape Detector V2 (B1, B2, B3)', display)

            # Handle keyboard input from camera window
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('r'):
                self.counters = {'B1': 0, 'B2': 0, 'B3': 0}
                self.tracked_shapes.clear()
                print("🧹 Counters reset!")  # Also shows in terminal

        cap.release()
        cv2.destroyAllWindows()
        self.running = False

        print("\n" + "=" * 60)
        print("📊 SESSION SUMMARY")
        print("=" * 60)
        print(f"Frames: {self.stats['frames']}")
        print(f"🔺 B1 detected: {self.stats['triangles']}")
        print(f"⭕ B2 detected: {self.stats['circles']}")
        print(f"🟦 B3 detected: {self.stats['squares']}")
        print("\n📊 FINAL COUNTS (TOP→BOTTOM only):")
        print(f"   B1 (Triangles): {self.counters['B1']}")
        print(f"   B2 (Circles): {self.counters['B2']}")
        print(f"   B3 (Squares): {self.counters['B3']}")
        print("=" * 60)


if __name__ == "__main__":
    detector = UltimateShapeDetectorV2()
    detector.run()