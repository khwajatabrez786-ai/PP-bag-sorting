# horizontal_line_shape_counter.py
import os
import cv2
import numpy as np
import pickle
import time
from datetime import datetime

# Triangle imports
from utils.geometric_validator import GeometricTriangleValidator

# Circle imports
from circle_utils.circle_validator import CircleValidator

# Square imports
from square_utils.square_validator import SquareValidator


class HorizontalLineShapeCounter:
    """
    DEBUG VERSION - Shows exactly what's happening
    """

    def __init__(self):
        # Initialize all validators
        self.triangle_validator = GeometricTriangleValidator()
        self.circle_validator = CircleValidator()
        self.square_validator = SquareValidator()

        print("\n" + "=" * 70)
        print("📊 HORIZONTAL LINE SHAPE COUNTER (DEBUG MODE)")
        print("=" * 70)

        # Settings
        self.settings = {
            'min_area': 500,
            'max_area': 50000,
            'canny_threshold1': 70,
            'canny_threshold2': 180,
            'min_confidence': 0.6,  # Lowered for testing
            'black_intensity': 60,
            'blur_amount': 5,
        }

        # FIXED HORIZONTAL LINE POSITION
        self.line_y = 360

        # COUNTERS
        self.counters = {
            'triangles': 0,
            'circles': 0,
            'squares': 0
        }

        # Track shapes
        self.tracked_shapes = {}  # id -> {'side': 'above'/'below', 'counted': False}

        self.frame_count = 0
        self.debug_info = []

    def preprocess(self, frame):
        """Preprocess frame for shape detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.settings['blur_amount'],
                                          self.settings['blur_amount']), 0)
        edges = cv2.Canny(blurred, self.settings['canny_threshold1'],
                          self.settings['canny_threshold2'])
        _, black_mask = cv2.threshold(blurred, self.settings['black_intensity'],
                                      255, cv2.THRESH_BINARY_INV)
        return cv2.bitwise_or(edges, black_mask)

    def detect_all_shapes(self, frame):
        """Detect triangles, circles, and squares"""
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

            # Create ID based on position
            shape_id = f"{cx // 20}_{cy // 20}"

            # Check for TRIANGLE
            tri_result = self.triangle_validator.validate_contour(contour)
            if tri_result.get('is_triangle', False) and tri_result['confidence'] >= self.settings['min_confidence']:
                detections['triangles'].append({
                    'id': f"tri_{shape_id}",
                    'centroid': (cx, cy),
                    'cy': cy,
                    'confidence': tri_result['confidence']
                })
                continue

            # Check for SQUARE
            square_result = self.square_validator.validate_contour(contour)
            if square_result.get('is_square', False) and square_result['confidence'] >= self.settings['min_confidence']:
                detections['squares'].append({
                    'id': f"sq_{shape_id}",
                    'centroid': (cx, cy),
                    'cy': cy,
                    'confidence': square_result['confidence']
                })
                continue

            # Check for CIRCLE
            circle_result = self.circle_validator.validate_contour(contour)
            if circle_result.get('is_circle', False) and circle_result['confidence'] >= self.settings['min_confidence']:
                detections['circles'].append({
                    'id': f"ci_{shape_id}",
                    'centroid': (cx, cy),
                    'cy': cy,
                    'confidence': circle_result['confidence']
                })
                continue

        return detections

    def update_counters(self, detections):
        """
        SIMPLE LOGIC: Count when shape changes side
        """
        current_ids = set()
        self.debug_info = []

        for shape_type in ['triangles', 'circles', 'squares']:
            for shape in detections[shape_type]:
                shape_id = shape['id']
                current_y = shape['cy']
                current_ids.add(shape_id)

                # Determine side
                current_side = 'ABOVE' if current_y < self.line_y else 'BELOW'

                # Store debug info
                self.debug_info.append(f"{shape_type[:3]}:{current_y}:{current_side}")

                if shape_id not in self.tracked_shapes:
                    # New shape - store its side
                    self.tracked_shapes[shape_id] = {
                        'type': shape_type,
                        'side': current_side,
                        'counted': False,
                        'last_y': current_y
                    }
                    print(f"🆕 New {shape_type} at y={current_y} ({current_side})")
                else:
                    # Existing shape - check for side change
                    prev_side = self.tracked_shapes[shape_id]['side']

                    if prev_side != current_side:
                        # SIDE CHANGE DETECTED!
                        print(f"⚠️ SIDE CHANGE: {shape_id} {prev_side} -> {current_side}")

                        if not self.tracked_shapes[shape_id]['counted']:
                            # COUNT IT!
                            self.counters[shape_type] += 1
                            self.tracked_shapes[shape_id]['counted'] = True
                            print(f"✅ COUNTED! {shape_type} now at {self.counters[shape_type]}")
                        else:
                            print(f"⏭️ Already counted this crossing")

                        # Update side
                        self.tracked_shapes[shape_id]['side'] = current_side

                    # Update position
                    self.tracked_shapes[shape_id]['last_y'] = current_y

        # Reset counted flag for shapes that have moved away from line
        for shape_id, data in self.tracked_shapes.items():
            if shape_id in current_ids and data.get('counted', False):
                # After counting, wait for them to move away before resetting
                if abs(data['last_y'] - self.line_y) > 50:
                    data['counted'] = False
                    print(f"🔄 Reset counted flag for {shape_id}")

    def run(self):
        """Main loop with DEBUG display"""
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n📹 Camera ready!")
        print("📏 DEBUG MODE - Watch terminal for messages!")
        print("=" * 70)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1

            # Detect shapes
            detections = self.detect_all_shapes(frame)

            # Update counters (watch terminal!)
            self.update_counters(detections)

            # Draw on frame
            display = frame.copy()

            # Draw line
            cv2.line(display, (0, self.line_y), (display.shape[1], self.line_y),
                     (0, 0, 255), 3)
            cv2.putText(display, f"LINE Y={self.line_y}", (10, self.line_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Draw shapes
            y_offset = 30
            for shape_type, color in [('triangles', (0, 255, 0)), ('circles', (0, 255, 255)), ('squares', (255, 0, 0))]:
                for shape in detections[shape_type]:
                    cx, cy = shape['centroid']
                    cv2.circle(display, (cx, cy), 8, color, -1)
                    cv2.putText(display, f"{shape['cy']}", (cx - 20, cy - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw counters BIG on screen
            cv2.putText(display, f"🔺:{self.counters['triangles']}", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            cv2.putText(display, f"⭕:{self.counters['circles']}", (50, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
            cv2.putText(display, f"🟦:{self.counters['squares']}", (50, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 3)

            # Draw debug info
            debug_text = " | ".join(self.debug_info[-3:])
            cv2.putText(display, debug_text, (50, 400),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('DEBUG - Shape Counter', display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    counter = HorizontalLineShapeCounter()
    counter.run()