# -*- coding: utf-8 -*-
import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import numpy as np
import pickle
import time
from datetime import datetime
from utils.geometric_validator import GeometricTriangleValidator

class BlackOutlineDetector:
    """
    Specialized detector for black outlined triangles
    Uses edge detection and contour analysis to find triangles
    """
    
    def __init__(self, model_path="models/model_latest.pkl"):
        self.validator = GeometricTriangleValidator()
        self.model = None
        
        # Load ML model if available
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ ML Model loaded")
        
        print("✅ Geometric validator ready")
        
        # Settings optimized for black outline detection
        self.settings = {
            'min_area': 300,
            'max_area': 50000,
            'canny_threshold1': 50,
            'canny_threshold2': 150,
            'min_confidence': 0.7,
            'black_intensity': 50,
        }
        
        self.stats = {'detections': 0, 'frames_processed': 0}
        
    def detect_black_outlines(self, frame):
        """
        Specialized method to detect black outlined triangles
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Method 1: Edge detection (best for black outlines)
        edges = cv2.Canny(gray, self.settings['canny_threshold1'], 
                         self.settings['canny_threshold2'])
        
        # Method 2: Black color detection
        _, black_mask = cv2.threshold(gray, self.settings['black_intensity'], 
                                      255, cv2.THRESH_BINARY_INV)
        
        # Combine both methods
        combined = cv2.bitwise_or(edges, black_mask)
        
        # Dilate to connect broken edges
        kernel = np.ones((3,3), np.uint8)
        dilated = cv2.dilate(combined, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if area < self.settings['min_area'] or area > self.settings['max_area']:
                continue
            
            # Approximate polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check if it has 3 vertices (triangle)
            if len(approx) == 3:
                # Validate with geometric rules
                result = self.validator.validate_contour(contour)
                
                if isinstance(result, dict) and result.get('is_triangle', False):
                    confidence = result.get('confidence', 0)
                    
                    # Additional check: verify it's likely a black outline
                    mask = np.zeros(gray.shape, np.uint8)
                    cv2.drawContours(mask, [contour], -1, 255, 2)
                    contour_pixels = gray[mask == 255]
                    
                    if len(contour_pixels) > 0:
                        avg_intensity = np.mean(contour_pixels)
                        if avg_intensity < 100:
                            confidence = min(1.0, confidence + 0.1)
                    
                    if confidence >= self.settings['min_confidence']:
                        detections.append({
                            'contour': contour,
                            'approx_contour': approx,
                            'confidence': confidence,
                            'type': result.get('type', 'Triangle'),
                            'area': area,
                            'method': 'black_outline'
                        })
        
        return detections
    
    def run_detector(self, camera_id=0):
        """
        Run the black outline triangle detector
        """
        print("\n" + "=" * 70)
        print("⬛ BLACK OUTLINE TRIANGLE DETECTOR")
        print("=" * 70)
        print("Specialized for:")
        print("  • Black outlined triangles")
        print("  • Hand-drawn triangles")
        print("  • Printed triangle outlines")
        print("  • Clear edge detection")
        print("=" * 70)
        
        # Initialize camera
        cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_id)
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n📹 Detector Active")
        print("   Press 'q' to quit")
        print("   Press 's' to save frame")
        print("   Press '+' to increase sensitivity")
        print("   Press '-' to decrease sensitivity")
        print("=" * 70)
        
        fps = 0
        fps_counter = 0
        fps_start = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 30:
                fps = 30 / (time.time() - fps_start)
                fps_start = time.time()
                fps_counter = 0
            
            self.stats['frames_processed'] += 1
            
            # Detect black outlined triangles
            detections = self.detect_black_outlines(frame)
            self.stats['detections'] += len(detections)
            
            # Draw detections
            display = frame.copy()
            
            # Show edge detection in a small window
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, self.settings['canny_threshold1'], 
                             self.settings['canny_threshold2'])
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            
            for det in detections:
                x, y, w, h = cv2.boundingRect(det['contour'])
                
                # Green for high confidence, yellow for medium
                if det['confidence'] > 0.9:
                    color = (0, 255, 0)  # Green
                else:
                    color = (0, 255, 255)  # Yellow
                
                # Draw bounding box and triangle
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 3)
                cv2.drawContours(display, [det['approx_contour']], -1, color, 3)
                cv2.drawContours(edges_colored, [det['approx_contour']], -1, color, 2)
                
                # Label
                label = f"Triangle ({det['confidence']:.2f})"
                cv2.putText(display, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Show edge detection view (smaller)
            edges_small = cv2.resize(edges_colored, (320, 240))
            display[10:250, display.shape[1]-330:display.shape[1]-10] = edges_small
            
            # Add HUD
            cv2.putText(display, f"Triangles: {len(detections)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, f"FPS: {fps:.1f}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(display, "BLACK OUTLINE MODE", (display.shape[1]-250, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            cv2.imshow('Black Outline Triangle Detector', display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, display)
                print(f"📸 Saved: {filename}")
            elif key == ord('+') or key == ord('='):
                self.settings['min_confidence'] = min(1.0, self.settings['min_confidence'] + 0.05)
                print(f"🔧 Min confidence: {self.settings['min_confidence']:.2f}")
            elif key == ord('-') or key == ord('_'):
                self.settings['min_confidence'] = max(0.5, self.settings['min_confidence'] - 0.05)
                print(f"🔧 Min confidence: {self.settings['min_confidence']:.2f}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print("\n📊 Session Stats:")
        print(f"   Frames: {self.stats['frames_processed']}")
        print(f"   Detections: {self.stats['detections']}")
        print("=" * 70)

if __name__ == "__main__":
    detector = BlackOutlineDetector()
    detector.run_detector()