# -*- coding: utf-8 -*-
import os
import cv2
import shutil
from datetime import datetime

from utils.auto_labeler import AutoLabeler
from utils.data_manager import DataManager


class ImageAdder:
    """
    Add images from camera or upload
    Automatically labels them and adds to dataset
    """

    def __init__(self):
        self.auto_labeler = AutoLabeler()
        self.data_manager = DataManager()

    def add_from_camera(self, num_images=10):
        """Capture images from camera and auto-label them"""
        print(f"\n📸 Capture {num_images} images from camera")
        print("   Press SPACE to capture, ESC to exit early")

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        captured = 0
        captured_images = []

        while captured < num_images:
            ret, frame = cap.read()
            if not ret:
                break

            # Show instructions
            display = frame.copy()
            cv2.putText(display, f"Captured: {captured}/{num_images}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, "SPACE to capture | ESC to exit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('Capture Triangles', display)

            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE
                # Save raw image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                raw_path = os.path.join("data", "raw", "captured",
                                        f"capture_{timestamp}.jpg")
                cv2.imwrite(raw_path, frame)
                captured_images.append(raw_path)
                captured += 1
                print(f"  ✓ Captured {captured}/{num_images}")

            elif key == 27:  # ESC
                break

        cap.release()
        cv2.destroyAllWindows()

        # Auto-label captured images
        if captured_images:
            print(f"\n🏷️  Auto-labeling {len(captured_images)} captured images...")
            report = self.auto_labeler.label_batch(
                os.path.join("data", "raw", "captured"),
                source='camera'
            )

            # Add to dataset
            print("\n📚 Adding to training dataset...")
            triangles_added = self.data_manager.add_labeled_folder(
                self.auto_labeler.labeled_triangles, 'triangle'
            )
            non_added = self.data_manager.add_labeled_folder(
                self.auto_labeler.labeled_non, 'non_triangle'
            )

            print(f"\n✅ Added to dataset:")
            print(f"   Triangles: {triangles_added}")
            print(f"   Non-triangles: {non_added}")

        return captured

    def add_from_folder(self, folder_path):
        """Add images from a folder and auto-label them"""
        if not os.path.exists(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            return 0

        # Copy to raw uploads
        dest_folder = os.path.join("data", "raw", "uploaded")
        os.makedirs(dest_folder, exist_ok=True)

        image_files = [f for f in os.listdir(folder_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        print(f"\n📂 Copying {len(image_files)} images from {folder_path}")
        copied = 0
        for img_file in image_files:
            src = os.path.join(folder_path, img_file)
            dst = os.path.join(dest_folder, f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{img_file}")
            shutil.copy2(src, dst)
            copied += 1

        # Auto-label
        print(f"\n🏷️  Auto-labeling {copied} uploaded images...")
        report = self.auto_labeler.label_batch(dest_folder, source='uploaded')

        # Add to dataset
        print("\n📚 Adding to training dataset...")
        triangles_added = self.data_manager.add_labeled_folder(
            self.auto_labeler.labeled_triangles, 'triangle'
        )
        non_added = self.data_manager.add_labeled_folder(
            self.auto_labeler.labeled_non, 'non_triangle'
        )

        print(f"\n✅ Added to dataset:")
        print(f"   Triangles: {triangles_added}")
        print(f"   Non-triangles: {non_added}")

        return copied

    def add_from_previous_project(self, project_path):
        """Import images from your previous project"""
        # Try common locations
        possible_paths = [
            os.path.join(project_path, "triangle_images"),
            os.path.join(project_path, "data", "labeled", "triangles"),
            project_path
        ]

        for path in possible_paths:
            if os.path.exists(path):
                print(f"\n📂 Found images in {path}")
                return self.add_from_folder(path)

        print("❌ Could not find triangle images in the specified path")
        return 0


# Command line interface
if __name__ == "__main__":
    adder = ImageAdder()

    while True:
        print("\n" + "=" * 50)
        print("📸 ADD IMAGES MENU")
        print("=" * 50)
        print("1. Capture from camera (auto-label)")
        print("2. Upload from folder (auto-label)")
        print("3. Import from previous project")
        print("4. Show labeling stats")
        print("5. Exit")

        choice = input("\nSelect option (1-5): ").strip()

        if choice == '1':
            num = input("How many images to capture? (default 10): ").strip()
            num = int(num) if num else 10
            adder.add_from_camera(num)

        elif choice == '2':
            folder = input("Enter folder path: ").strip()
            if folder:
                adder.add_from_folder(folder)

        elif choice == '3':
            project_path = input(
                "Enter previous project path (default: D:\\advance triangle detection\\project): ").strip()
            if not project_path:
                project_path = r"D:\advance triangle detection\project"
            adder.add_from_previous_project(project_path)

        elif choice == '4':
            stats = adder.auto_labeler.get_stats()
            print(f"\n📊 Labeling Statistics:")
            print(f"   Total labeled: {stats['labeled']}")
            print(f"   Triangles: {stats['triangles']}")
            print(f"   Non-triangles: {stats['non_triangles']}")

        elif choice == '5':
            break