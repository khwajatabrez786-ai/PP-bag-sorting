import cv2
import numpy as np
from ultimate_shape_detector_v2 import UltimateShapeDetectorV2


class WebShapeDetectorWrapper:
    """
    Wrapper that removes the counter box from display
    """

    def __init__(self):
        print("🔧 Initializing detector wrapper...")
        self.detector = UltimateShapeDetectorV2()
        # Lower confidence thresholds for better detection
        self.detector.settings['min_confidence'] = 0.5  # Lower from 0.7
        print(f"✅ Detector wrapper ready")
        print(f"⚙️ Min confidence: {self.detector.settings['min_confidence']}")

    def process_frame(self, frame):
        """Process frame and return annotated version WITHOUT counter box"""
        if frame is None:
            return None

        try:
            # Make a copy
            working_frame = frame.copy()

            # Detect shapes
            detections = self.detector.detect_all_shapes(working_frame)

            # Update counters
            self.detector.update_crossing_counters(detections)

            # Update stats
            self.detector.stats['frames'] += 1

            # Draw on frame (without counter box)
            result = self._draw_clean(working_frame, detections)

            # Add status text to show detection is working
            h, w = result.shape[:2]
            total_detected = len(detections['triangles']) + len(detections['circles']) + len(detections['squares'])

            # Show detection status
            status_color = (0, 255, 0) if total_detected > 0 else (0, 0, 255)
            cv2.putText(result, f"Detected: {total_detected}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            # Show counter values
            cv2.putText(result,
                        f"B1:{self.detector.counters['B1']} B2:{self.detector.counters['B2']} B3:{self.detector.counters['B3']}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            return result

        except Exception as e:
            print(f"Error in process_frame: {e}")
            return frame

    def _draw_clean(self, frame, detections):
        """Draw only shapes, NO counter box"""
        display = frame.copy()
        h, w = display.shape[:2]

        # Draw horizontal line (thin)
        cv2.line(display, (0, self.detector.line_y), (w, self.detector.line_y),
                 (0, 0, 255), 2)

        # Draw triangles (B1 - GREEN)
        for det in detections['triangles']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 0), 2)
            cv2.putText(display, "B1", (x + 5, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Draw circles (B2 - YELLOW)
        for det in detections['circles']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 255), 3)
            cv2.drawContours(display, [det['contour']], -1, (0, 255, 255), 2)
            cv2.putText(display, "B2", (x + 5, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Draw squares (B3 - BLUE)
        for det in detections['squares']:
            x, y, bw, bh = cv2.boundingRect(det['contour'])
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (255, 0, 0), 3)
            cv2.drawContours(display, [det['contour']], -1, (255, 0, 0), 2)
            cv2.putText(display, "B3", (x + 5, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        return display

    def reset_counters(self):
        """Reset all counters"""
        self.detector.counters = {'B1': 0, 'B2': 0, 'B3': 0}
        self.detector.tracked_shapes.clear()

    @property
    def counters(self):
        return self.detector.counters

    @property
    def settings(self):
        return self.detector.settings