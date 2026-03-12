# circle_utils/circle_visualizer.py
import cv2
import numpy as np


class CircleVisualizer:
    """Visualization for circle detection"""

    @staticmethod
    def draw_detections(frame, detections):
        display = frame.copy()

        for det in detections:
            x, y, w, h = cv2.boundingRect(det['contour'])

            # Yellow for circles
            color = (0, 255, 255)

            cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
            cv2.drawContours(display, [det['contour']], -1, color, 3)

            cv2.putText(display, f"Circle ({det['confidence']:.2f})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return display