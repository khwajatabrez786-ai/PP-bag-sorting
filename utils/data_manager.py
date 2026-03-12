# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
import pickle
import json
from datetime import datetime
from .geometric_validator import GeometricTriangleValidator


class DataManager:
    """
    Manages all training data - saves, loads, and tracks everything
    This is your "memory" - it remembers all training images
    """

    def __init__(self, data_dir="data/training", models_dir="models"):
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.validator = GeometricTriangleValidator()

        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(os.path.join(models_dir, "backups"), exist_ok=True)

        # Load or create dataset
        self.dataset_path = os.path.join(data_dir, "dataset.npz")
        self.metadata_path = os.path.join(data_dir, "metadata.json")
        self.history_path = os.path.join(models_dir, "training_history.json")

        self.X = []  # Features
        self.y = []  # Labels
        self.image_paths = []  # Original image paths
        self.triangle_properties = []  # Detailed properties

        self.load_dataset()

    def extract_features(self, contour):
        """Extract geometric features for ML"""
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)

        if len(approx) != 3:
            return None

        pts = approx.reshape(3, 2)

        # Calculate all geometric properties
        sides = [
            np.linalg.norm(pts[1] - pts[0]),
            np.linalg.norm(pts[2] - pts[1]),
            np.linalg.norm(pts[0] - pts[2])
        ]

        perimeter = sum(sides)

        # Normalized features (scale-invariant)
        norm_sides = [s / perimeter for s in sides]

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

        norm_angles = [a / 180 for a in angles]

        # Shape descriptors
        area = cv2.contourArea(approx)
        compactness = area / (perimeter ** 2) if perimeter > 0 else 0

        # Ratios
        side_ratio = max(sides) / min(sides) if min(sides) > 0 else 0
        angle_ratio = max(angles) / min(angles) if min(angles) > 0 else 0

        # Combined feature vector
        features = np.array([
            len(approx),  # 3
            norm_sides[0], norm_sides[1], norm_sides[2],
            norm_angles[0], norm_angles[1], norm_angles[2],
            compactness * 100,
            side_ratio / 10,  # Normalize
            angle_ratio / 10,
            area / 10000,  # Normalize area
            perimeter / 1000,  # Normalize perimeter
        ])

        return features

    def add_triangle(self, image_path, contour=None):
        """Add a verified triangle to the dataset"""
        img = cv2.imread(image_path)
        if img is None:
            return False

        if contour is None:
            # Extract contour automatically
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return False

            contour = max(contours, key=cv2.contourArea)

        # Validate geometrically
        result = self.validator.validate_contour(contour)

        if result['is_triangle']:
            features = self.extract_features(contour)

            if features is not None:
                self.X.append(features)
                self.y.append(1)  # 1 = triangle
                self.image_paths.append(image_path)
                self.triangle_properties.append(result)

                self.save_dataset()
                return True

        return False

    def add_non_triangle(self, image_path, contour=None):
        """Add a verified non-triangle to the dataset"""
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

        if not result['is_triangle']:
            features = self.extract_features(contour)

            if features is not None:
                self.X.append(features)
                self.y.append(0)  # 0 = non-triangle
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
            if '_meta.json' in img_file:
                continue

            img_path = os.path.join(folder_path, img_file)

            if label == 'triangle':
                if self.add_triangle(img_path):
                    added += 1
            else:
                if self.add_non_triangle(img_path):
                    added += 1

        return added

    def load_dataset(self):
        """Load existing dataset"""
        if os.path.exists(self.dataset_path):
            data = np.load(self.dataset_path, allow_pickle=True)
            self.X = list(data['X'])
            self.y = list(data['y'])
            self.image_paths = list(data['paths'])

        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r') as f:
                self.triangle_properties = json.load(f)

        print(f"📊 Loaded dataset: {len(self.X)} samples")

    def save_dataset(self):
        """Save dataset"""
        np.savez(self.dataset_path,
                 X=np.array(self.X),
                 y=np.array(self.y),
                 paths=np.array(self.image_paths))

        with open(self.metadata_path, 'w') as f:
            json.dump(self.triangle_properties, f, indent=2)

        print(f"💾 Dataset saved: {len(self.X)} samples")

    def get_training_data(self):
        """Get features and labels for training"""
        return np.array(self.X), np.array(self.y)

    def get_stats(self):
        """Get dataset statistics"""
        X, y = self.get_training_data()
        return {
            'total_samples': len(X),
            'triangles': sum(y == 1),
            'non_triangles': sum(y == 0),
            'feature_dim': X.shape[1] if len(X) > 0 else 0,
            'triangle_properties': self.triangle_properties
        }

    def save_model_backup(self, model, name=None):
        # History saving temporarily disabled
        return backup_path
