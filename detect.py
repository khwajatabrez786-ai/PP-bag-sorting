# -*- coding: utf-8 -*-
import os

os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import numpy as np
import pickle
import time
from datetime import datetime

from utils.geometric_validator import GeometricTriangleValidator
from utils.visualizer import Visualizer


class SmartDetector:
    def __init__(self, model_path="models/model_latest.pkl"):
        self.validator = GeometricTriangleValidator()
        self.model = None
        self.use_ml = False
        self.use_geometric = True

        # Load ML model if available
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            self.use_ml = True
            print(f"✅ ML Model loaded from {model_path}")

        print("✅ Geometric validator ready")

        self.stats = {'geometric_only': 0, 'ml_only': 0, 'both': 0}

    def extract_features_for_ml(self, contour):
        """Extract features for ML prediction"""
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)

        if len(approx) != 3:
            return None

        pts = approx.reshape(3, 2)
        sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 3]) for i in range(3)]
        perimeter = sum(sides)

        # Angles
        def angle(p1, p2, p3):
            v1 = p1 - p2
            v2 = p3 - p2
            cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            return np.degrees(np.arccos(np.clip(cos, -1, 1)))

        angles = [
            angle(pts[1], pts[0], pts[2]),
            angle(pts[0], pts[1], pts[2]),
            angle(pts[0], pts[2], pts[1])
        ]

        area = cv2.contourArea(approx)

        features = np.array([
            3,
            sides[0] / perimeter, sides[1] / perimeter, sides[2] / perimeter,
            angles[0] / 180, angles[1] / 180, angles[2] / 180,
            area / (perimeter ** 2) * 100,
            max(sides) / min(sides) / 10,
            max(angles) / min(angles) / 10,
            area / 10000,
            perimeter / 1000
        ])

        return features.reshape(1, -1)

    def detect(self, frame):
        """Detect triangles in frame using selected methods"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        detections = []

        # Try multiple thresholds
        for thresh_val in [120, 130, 140]:
            _, thresh = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if cv2.contourArea(contour) < 300:
                    continue

                # Geometric validation
                geo_result = self.validator.validate_contour(contour) if self.use_geometric else None

                # ML prediction
                ml_pred = None
                ml_conf = 0
                if self.use_ml and self.model and len(
                        cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)) == 3:
                    features = self.extract_features_for_ml(contour)
                    if features is not None:
                        ml_pred = self.model.predict(features)[0]
                        ml_conf = self.model.predict_proba(features)[0][1] if hasattr(self.model,
                                                                                      'predict_proba') else 0.5

                # Combined decision
                is_triangle = False
                if geo_result and geo_result['is_triangle']:
                    is_triangle = True
                    self.stats['geometric_only'] += 1
                    detections.append(geo_result)
                elif ml_pred == 1 and ml_conf > 0.7:
                    is_triangle = True
                    self.stats['ml_only'] += 1
                    # Create basic detection
                    detections.append({
                        'is_triangle': True,
                        'confidence': ml_conf,
                        'contour': contour,
                        'approx_contour': cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True),
                        'type': 'ML Detected',
                        'rules_passed': [f"ML confidence: {ml_conf:.2f}"],
                        'rules_failed': []
                    })

        return detections

    def toggle_mode(self, mode):
        """Toggle detection modes"""
        if mode == 'geometric':
            self.use_geometric = not self.use_geometric
            print(f"Geometric detection: {'ON' if self.use_geometric else 'OFF'}")
        elif mode == 'ml':
            if self.model:
                self.use_ml = not self.use_ml
                print(f"ML detection: {'ON' if self.use_ml else 'OFF'}")
            else:
                print("❌ No ML model loaded")


def main():
    print("=" * 70)
    print("🔺 ULTIMATE TRIANGLE DETECTOR")
    print("=" * 70)
    print("\nThis detector combines geometric rules and ML")
    print("It knows what a triangle REALLY is!")

    # Initialize detector
    detector = SmartDetector()

    # Initialize camera
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n📸 Camera ready")
    print("\n🎮 Controls:")
    print("   'q' - Quit")
    print("   'g' - Toggle geometric detection (ON/OFF)")
    print("   'm' - Toggle ML detection (ON/OFF)")
    print("   's' - Save current frame for training")
    print("   'd' - Show/hide details")
    print("=" * 70)

    show_details = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect triangles
        detections = detector.detect(frame)

        # Visualize
        display = Visualizer.show_detection(frame, detections, show_details)

        # Show mode info
        mode_text = f"Geometric: {'ON' if detector.use_geometric else 'OFF'} | ML: {'ON' if detector.use_ml else 'OFF'}"
        cv2.putText(display, mode_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(display, f"Triangles: {len(detections)}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        cv2.imshow('Ultimate Triangle Detector', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('g'):
            detector.toggle_mode('geometric')
        elif key == ord('m'):
            detector.toggle_mode('ml')
        elif key == ord('s'):
            # Save frame for training
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join("data", "raw", "captured", f"manual_{timestamp}.jpg")
            cv2.imwrite(path, frame)
            print(f"📸 Saved: {path}")
        elif key == ord('d'):
            show_details = not show_details

    cap.release()
    cv2.destroyAllWindows()

    print("\n📊 Detection Stats:")
    print(f"   Geometric detections: {detector.stats['geometric_only']}")
    print(f"   ML detections: {detector.stats['ml_only']}")
    print("=" * 70)


if __name__ == "__main__":
    main()