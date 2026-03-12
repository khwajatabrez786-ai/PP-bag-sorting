# -*- coding: utf-8 -*-
import os
import cv2
import shutil
import json
from datetime import datetime
from .geometric_validator import GeometricTriangleValidator


class AutoLabeler:
    """
    Automatically labels images as triangle or not-triangle
    Saves them to appropriate folders
    """

    def __init__(self, base_dir="data"):
        self.validator = GeometricTriangleValidator()
        self.base_dir = base_dir
        self.stats = {'labeled': 0, 'triangles': 0, 'non_triangles': 0}

        # Create necessary folders
        self.raw_captured = os.path.join(base_dir, "raw", "captured")
        self.raw_uploaded = os.path.join(base_dir, "raw", "uploaded")
        self.labeled_triangles = os.path.join(base_dir, "labeled", "triangles")
        self.labeled_non = os.path.join(base_dir, "labeled", "not_triangles")

        for folder in [self.raw_captured, self.raw_uploaded,
                       self.labeled_triangles, self.labeled_non]:
            os.makedirs(folder, exist_ok=True)

    def label_image(self, image_path, source='uploaded'):
        """
        Automatically label a single image
        Returns: (label, confidence, details)
        """
        result = self.validator.validate_image(image_path)

        if result is None:
            return None, 0, "Invalid image"

        filename = os.path.basename(image_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if len(result['triangles']) > 0:
            # At least one triangle found - label as triangle
            label = 'triangle'
            dest_folder = self.labeled_triangles

            # Get the best triangle
            best_triangle = max(result['triangles'], key=lambda x: x['confidence'])
            confidence = best_triangle['confidence']

            # Create a JSON-serializable version of validation data
            validation_summary = {
                'confidence': best_triangle['confidence'],
                'type': best_triangle['type'],
                'vertices': best_triangle['vertices'],
                'area': best_triangle['area'],
                'perimeter': best_triangle['perimeter'],
                'sides': best_triangle['sides'],
                'angles': best_triangle['angles'],
                'rules_passed': best_triangle['rules_passed'][:3],  # Just first 3 rules
                'num_triangles': len(result['triangles'])
            }

            details = {
                'num_triangles': len(result['triangles']),
                'best_confidence': confidence,
                'triangle_types': [t['type'] for t in result['triangles']],
                'validation': validation_summary
            }
            self.stats['triangles'] += 1
        else:
            # No triangles found
            label = 'not_triangle'
            dest_folder = self.labeled_non
            confidence = 0.0
            details = {
                'num_shapes': result['total_shapes'],
                'vertex_counts': [s['vertices'] for s in result['other_shapes']]
            }
            self.stats['non_triangles'] += 1

        # Copy image to labeled folder with metadata
        new_filename = f"{timestamp}_{label}_{filename}"
        dest_path = os.path.join(dest_folder, new_filename)
        shutil.copy2(image_path, dest_path)

        # Save metadata (JSON serializable only)
        metadata = {
            'original': filename,
            'label': label,
            'confidence': float(confidence) if confidence else 0.0,
            'timestamp': timestamp,
            'source': source,
            'details': details
        }

        meta_path = os.path.join(dest_folder, f"{timestamp}_{label}_meta.json")
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        self.stats['labeled'] += 1

        return label, confidence, metadata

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
                status = "✓" if label == 'triangle' else "○"
                print(f"  {status} {i + 1:2d}. {img_file:30} → {label.upper()} (conf: {conf:.2f})")
                results.append(meta)
            else:
                print(f"  ✗ {i + 1:2d}. {img_file:30} → Failed")

        # Save batch report
        report = {
            'date': datetime.now().isoformat(),
            'source': source,
            'total': len(results),
            'triangles': self.stats['triangles'],
            'non_triangles': self.stats['non_triangles'],
            'results': results
        }

        report_path = os.path.join(self.base_dir, "labeled", f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        return report

    def get_stats(self):
        """Get labeling statistics"""
        return self.stats