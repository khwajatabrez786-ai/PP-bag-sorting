# circle_utils/circle_auto_labeler.py
import os
import cv2
import shutil
import json
from datetime import datetime
from .circle_validator import CircleValidator


class CircleAutoLabeler:
    """Automatically labels images as circle or not-circle"""

    def __init__(self, base_dir="circle_data"):
        self.validator = CircleValidator()
        self.base_dir = base_dir
        self.stats = {'labeled': 0, 'circles': 0, 'non_circles': 0}

        # Create necessary folders
        self.raw_captured = os.path.join(base_dir, "raw", "captured")
        self.raw_uploaded = os.path.join(base_dir, "raw", "uploaded")
        self.labeled_circles = os.path.join(base_dir, "labeled", "circles")
        self.labeled_non = os.path.join(base_dir, "labeled", "not_circles")

        for folder in [self.raw_captured, self.raw_uploaded,
                       self.labeled_circles, self.labeled_non]:
            os.makedirs(folder, exist_ok=True)

    def label_image(self, image_path, source='uploaded'):
        """Automatically label a single image"""
        img = cv2.imread(image_path)
        if img is None:
            return None, 0, "Invalid image"

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Try multiple thresholds
        circles_found = []

        for thresh_val in [100, 120, 140]:
            _, thresh = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if cv2.contourArea(contour) < 300:
                    continue

                result = self.validator.validate_contour(contour)
                if result.get('is_circle', False):
                    circles_found.append(result)

        filename = os.path.basename(image_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if len(circles_found) > 0:
            label = 'circle'
            dest_folder = self.labeled_circles
            best_circle = max(circles_found, key=lambda x: x.get('confidence', 0))
            confidence = best_circle.get('confidence', 0)
            self.stats['circles'] += 1
        else:
            label = 'not_circle'
            dest_folder = self.labeled_non
            confidence = 0.0
            self.stats['non_circles'] += 1

        # Copy image to labeled folder
        new_filename = f"{timestamp}_{label}_{filename}"
        dest_path = os.path.join(dest_folder, new_filename)
        shutil.copy2(image_path, dest_path)

        self.stats['labeled'] += 1

        return label, confidence, {'timestamp': timestamp}

    def label_batch(self, folder_path, source='uploaded'):
        """Label all images in a folder"""
        results = []
        image_files = [f for f in os.listdir(folder_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        print(f"\n📂 Found {len(image_files)} images to label")

        for i, img_file in enumerate(image_files):
            img_path = os.path.join(folder_path, img_file)
            label, conf, meta = self.label_image(img_path, source)

            if label:
                status = "✓" if label == 'circle' else "○"
                print(f"  {status} {i + 1:2d}. {img_file:30} → {label.upper()} (conf: {conf:.2f})")
                results.append(meta)

        return results