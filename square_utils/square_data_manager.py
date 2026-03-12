# square_utils/square_data_manager.py
import os
import cv2
import numpy as np
import pickle
import json
from datetime import datetime
from .square_validator import SquareValidator


class SquareDataManager:
    """Manages square training data"""

    def __init__(self, data_dir="square_data/training", models_dir="square_models"):
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.validator = SquareValidator()

        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)

        self.dataset_path = os.path.join(data_dir, "square_dataset.npz")

        self.X = []  # Features
        self.y = []  # Labels (1=square, 0=not_square)
        self.image_paths = []

        self.load_dataset()

    def extract_features(self, contour):
        """Extract square features for ML"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            return None

        # Square-specific features
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h != 0 else 0

        # Approximate polygon
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        # Get corner angles
        angles = []
        if vertices == 4:
            pts = approx.reshape(4, 2)
            for i in range(4):
                p1 = pts[i]
                p2 = pts[(i + 1) % 4]
                p3 = pts[(i + 2) % 4]

                v1 = p1 - p2
                v2 = p3 - p2
                dot = np.dot(v1, v2)
                norm = np.linalg.norm(v1) * np.linalg.norm(v2)
                if norm > 0:
                    cos_angle = dot / norm
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle = np.degrees(np.arccos(cos_angle))
                    angles.append(angle)

        avg_angle = np.mean(angles) if angles else 90
        angle_variance = np.var(angles) if angles else 0

        features = np.array([
            area / 10000,
            perimeter / 1000,
            vertices,
            aspect_ratio,
            solidity,
            avg_angle / 180,
            angle_variance / 100
        ])

        return features

    def add_square(self, image_path, contour=None):
        """Add a verified square to dataset"""
        img = cv2.imread(image_path)
        if img is None:
            return False

        if contour is None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return False
            contour = max(contours, key=cv2.contourArea)

        result = self.validator.validate_contour(contour)

        if result.get('is_square', False):
            features = self.extract_features(contour)
            if features is not None:
                self.X.append(features)
                self.y.append(1)
                self.image_paths.append(image_path)
                self.save_dataset()
                return True

        return False

    def add_non_square(self, image_path, contour=None):
        """Add a verified non-square to dataset"""
        img = cv2.imread(image_path)
        if img is None:
            return False

        if contour is None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return False
            contour = max(contours, key=cv2.contourArea)

        features = self.extract_features(contour)
        if features is not None:
            self.X.append(features)
            self.y.append(0)
            self.image_paths.append(image_path)
            self.save_dataset()
            return True

        return False

    def add_labeled_folder(self, folder_path, label):
        """Add all images from a labeled folder"""
        added = 0
        image_files = [f for f in os.listdir(folder_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        for img_file in image_files:
            img_path = os.path.join(folder_path, img_file)
            if label == 'square':
                if self.add_square(img_path):
                    added += 1
            else:
                if self.add_non_square(img_path):
                    added += 1

        return added

    def load_dataset(self):
        """Load existing dataset"""
        if os.path.exists(self.dataset_path):
            data = np.load(self.dataset_path, allow_pickle=True)
            self.X = list(data['X'])
            self.y = list(data['y'])
            self.image_paths = list(data['paths'])

        print(f"📊 Loaded square dataset: {len(self.X)} samples")

    def save_dataset(self):
        """Save dataset"""
        np.savez(self.dataset_path,
                 X=np.array(self.X),
                 y=np.array(self.y),
                 paths=np.array(self.image_paths))

        print(f"💾 Square dataset saved: {len(self.X)} samples")

    def get_training_data(self):
        return np.array(self.X), np.array(self.y)