# circle_utils/circle_data_manager.py
import os
import cv2
import numpy as np
import pickle
import json
from datetime import datetime
from .circle_validator import CircleValidator


class CircleDataManager:
    """Manages circle training data"""

    def __init__(self, data_dir="circle_data/training", models_dir="circle_models"):
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.validator = CircleValidator()

        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)

        self.dataset_path = os.path.join(data_dir, "circle_dataset.npz")

        self.X = []  # Features
        self.y = []  # Labels (1=circle, 0=not_circle)
        self.image_paths = []

        self.load_dataset()

    def extract_features(self, contour):
        """Extract circle features for ML"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            return None

        # Circle-specific features
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h != 0 else 0

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        # Approximate polygon to get vertex count
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)

        features = np.array([
            area / 10000,  # Normalized area
            perimeter / 1000,  # Normalized perimeter
            circularity,  # How circle-like
            aspect_ratio,  # Width/height ratio
            solidity,  # Convexity
            vertices / 20  # Normalized vertex count
        ])

        return features

    def add_circle(self, image_path, contour=None):
        """Add a verified circle to dataset"""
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

        if result.get('is_circle', False):
            features = self.extract_features(contour)
            if features is not None:
                self.X.append(features)
                self.y.append(1)
                self.image_paths.append(image_path)
                self.save_dataset()
                return True

        return False

    def add_non_circle(self, image_path, contour=None):
        """Add a verified non-circle to dataset"""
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
            if label == 'circle':
                if self.add_circle(img_path):
                    added += 1
            else:
                if self.add_non_circle(img_path):
                    added += 1

        return added

    def load_dataset(self):
        """Load existing dataset"""
        if os.path.exists(self.dataset_path):
            data = np.load(self.dataset_path, allow_pickle=True)
            self.X = list(data['X'])
            self.y = list(data['y'])
            self.image_paths = list(data['paths'])

        print(f"📊 Loaded circle dataset: {len(self.X)} samples")

    def save_dataset(self):
        """Save dataset"""
        np.savez(self.dataset_path,
                 X=np.array(self.X),
                 y=np.array(self.y),
                 paths=np.array(self.image_paths))

        print(f"💾 Circle dataset saved: {len(self.X)} samples")

    def get_training_data(self):
        return np.array(self.X), np.array(self.y)
