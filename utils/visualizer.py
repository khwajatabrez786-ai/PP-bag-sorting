# -*- coding: utf-8 -*-
import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime


class Visualizer:
    """Shows training stats and visualizations"""

    @staticmethod
    def show_detection(frame, detections, show_details=True):
        """Draw detections on frame"""
        display = frame.copy()

        for det in detections:
            x, y, w, h = cv2.boundingRect(det['contour'])

            # Color based on confidence
            if det['confidence'] > 0.9:
                color = (0, 255, 0)  # Green - high confidence
            elif det['confidence'] > 0.7:
                color = (255, 255, 0)  # Cyan - medium confidence
            else:
                color = (0, 255, 255)  # Yellow - low confidence

            # Draw triangle
            cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
            cv2.drawContours(display, [det['approx_contour']], -1, color, 2)

            # Show info
            info = f"{det['type']} ({det['confidence']:.2f})"
            cv2.putText(display, info, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if show_details and 'rules_passed' in det:
                for i, rule in enumerate(det['rules_passed'][:3]):
                    cv2.putText(display, rule, (x, y + h + 20 + i * 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        return display

    @staticmethod
    def plot_training_history(history_path):
        """Plot training history"""
        import json
        with open(history_path, 'r') as f:
            history = json.load(f)

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # Plot 1: Samples over time
        dates = [h['timestamp'][:10] for h in history]
        samples = [h['stats']['total_samples'] for h in history]
        axes[0, 0].plot(dates, samples, marker='o')
        axes[0, 0].set_title('Total Samples Over Time')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Samples')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Plot 2: Triangle vs Non-triangle
        triangles = [h['stats']['triangles'] for h in history]
        non_tri = [h['stats']['non_triangles'] for h in history]
        axes[0, 1].bar(range(len(history)), triangles, label='Triangles', alpha=0.7)
        axes[0, 1].bar(range(len(history)), non_tri, bottom=triangles, label='Non-triangles', alpha=0.7)
        axes[0, 1].set_title('Dataset Composition')
        axes[0, 1].set_xlabel('Training Session')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].legend()

        # Plot 3: Triangle types
        if history and 'stats' in history[-1]:
            props = history[-1]['stats'].get('triangle_properties', [])
            if props:
                types = [p.get('type', 'Unknown') for p in props]
                unique, counts = np.unique(types, return_counts=True)
                axes[1, 0].pie(counts, labels=unique, autopct='%1.1f%%')
                axes[1, 0].set_title('Triangle Types')

        # Plot 4: Confidence distribution
        if history and 'stats' in history[-1]:
            props = history[-1]['stats'].get('triangle_properties', [])
            if props:
                confidences = [p.get('confidence', 0) for p in props]
                axes[1, 1].hist(confidences, bins=10, alpha=0.7, color='green')
                axes[1, 1].set_title('Confidence Distribution')
                axes[1, 1].set_xlabel('Confidence')
                axes[1, 1].set_ylabel('Count')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def print_stats(stats):
        """Print formatted statistics"""
        print("\n" + "=" * 50)
        print("📊 DATASET STATISTICS")
        print("=" * 50)
        print(f"Total samples:     {stats['total_samples']}")
        print(f"Triangles:         {stats['triangles']} ({stats['triangles'] / stats['total_samples'] * 100:.1f}%)")
        print(
            f"Non-triangles:     {stats['non_triangles']} ({stats['non_triangles'] / stats['total_samples'] * 100:.1f}%)")
        print(f"Feature dimension: {stats['feature_dim']}")

        if stats['triangle_properties']:
            print("\n🔺 Triangle Types:")
            types = {}
            for t in stats['triangle_properties']:
                if isinstance(t, dict) and 'type' in t:
                    types[t['type']] = types.get(t['type'], 0) + 1

            for t, count in types.items():
                print(f"   {t}: {count}")

        print("=" * 50)