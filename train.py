# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from datetime import datetime

from utils.data_manager import DataManager
from utils.auto_labeler import AutoLabeler
from utils.visualizer import Visualizer


class TriangleTrainer:
    def __init__(self):
        self.data_manager = DataManager()
        self.auto_labeler = AutoLabeler()
        self.model = None

    def train(self, use_all_data=True):
        """
        Train the model on all available data
        The model learns what a triangle REALLY is
        """
        print("\n" + "=" * 60)
        print("🔺 TRIANGLE DETECTOR TRAINING")
        print("=" * 60)

        # Get training data
        X, y = self.data_manager.get_training_data()

        if len(X) == 0:
            print("❌ No training data found!")
            print("   Please add images first using:")
            print("   python add_images.py")
            return None

        print(f"\n📊 Training with {len(X)} samples")
        print(f"   Triangles: {sum(y == 1)}")
        print(f"   Non-triangles: {sum(y == 0)}")

        # Train Random Forest
        print("\n🤖 Training model...")
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            random_state=42
        )

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train
        self.model.fit(X_train, y_train)

        # Evaluate
        train_acc = self.model.score(X_train, y_train)
        test_acc = self.model.score(X_test, y_test)

        print(f"\n📈 Results:")
        print(f"   Training accuracy: {train_acc * 100:.2f}%")
        print(f"   Testing accuracy:  {test_acc * 100:.2f}%")

        # Feature importance
        feature_names = ['vertices', 'side1', 'side2', 'side3',
                         'angle1', 'angle2', 'angle3', 'compactness',
                         'side_ratio', 'angle_ratio', 'norm_area', 'norm_perim']

        importances = self.model.feature_importances_
        print("\n🔍 What the model learned (feature importance):")
        for name, imp in sorted(zip(feature_names, importances),
                                key=lambda x: x[1], reverse=True):
            print(f"   {name}: {imp * 100:.1f}%")

        # Save model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join("models", f"model_{timestamp}.pkl")

        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        # Also save as latest
        with open(os.path.join("models", "model_latest.pkl"), 'wb') as f:
            pickle.dump(self.model, f)

        # Save backup
        self.data_manager.save_model_backup(self.model, f"model_{timestamp}.pkl")

        print(f"\n💾 Model saved to: {model_path}")

        # Show stats
        stats = self.data_manager.get_stats()
        Visualizer.print_stats(stats)

        return self.model

    def quick_train(self):
        """Quick training with current data"""
        return self.train()


# Command line interface
if __name__ == "__main__":
    trainer = TriangleTrainer()

    while True:
        print("\n" + "=" * 50)
        print("TRAINING MENU")
        print("=" * 50)
        print("1. Train model (use all data)")
        print("2. Show dataset statistics")
        print("3. View training history")
        print("4. Exit")

        choice = input("\nSelect option (1-4): ").strip()

        if choice == '1':
            trainer.train()
        elif choice == '2':
            stats = trainer.data_manager.get_stats()
            Visualizer.print_stats(stats)
        elif choice == '3':
            if os.path.exists("models/training_history.json"):
                Visualizer.plot_training_history("models/training_history.json")
            else:
                print("No training history found")
        elif choice == '4':
            break