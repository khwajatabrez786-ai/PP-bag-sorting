import cv2
import threading
import time
import numpy as np
from web_detector_wrapper import WebShapeDetectorWrapper


class ShapeDetectorWorker:
    def __init__(self):
        print("🔧 Initializing worker...")
        self.detector = WebShapeDetectorWrapper()
        self.running = False
        self.paused = False
        self.thread = None
        self.lock = threading.Lock()
        self.last_frame = None
        self.counters = {'B1': 0, 'B2': 0, 'B3': 0}
        self.frame_count = 0
        print("✅ Worker initialized")

    def start(self):
        if self.thread is None or not self.thread.is_alive():
            self.running = True
            self.paused = False
            self.thread = threading.Thread(target=self._run)
            self.thread.daemon = True
            self.thread.start()
            print("📹 Camera thread started")

    def _run(self):
        # Open camera - using the exact same method that worked in simple test
        print("Opening camera...")

        # Try multiple backends
        cap = None
        for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            try:
                cap = cv2.VideoCapture(0, backend)
                if cap.isOpened():
                    print(f"✅ Camera opened with backend: {backend}")
                    break
            except:
                continue

        if not cap or not cap.isOpened():
            cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Could not open camera")
            return

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("✅ Camera ready - streaming...")

        while self.running:
            if not self.paused:
                ret, frame = cap.read()
                if ret and frame is not None:
                    try:
                        # Process frame through detector
                        annotated = self.detector.process_frame(frame)

                        # Update counters
                        with self.lock:
                            self.counters = self.detector.counters.copy()

                        # Encode to JPEG
                        ret, jpeg = cv2.imencode('.jpg', annotated,
                                                 [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ret:
                            with self.lock:
                                self.last_frame = jpeg.tobytes()

                            self.frame_count += 1
                            if self.frame_count % 100 == 0:
                                print(f"📊 Frames: {self.frame_count}, Counters: {self.counters}")

                    except Exception as e:
                        print(f"❌ Error processing frame: {e}")
                else:
                    print("⚠️ Failed to grab frame")
                    time.sleep(0.1)
            else:
                time.sleep(0.1)

        cap.release()
        print("📹 Camera released")

    def get_frame(self):
        with self.lock:
            return self.last_frame

    def reset_counters(self):
        self.detector.reset_counters()
        with self.lock:
            self.counters = self.detector.counters.copy()
        print("🧹 Counters reset")

    def pause(self):
        self.paused = True
        print("⏸️ Paused")

    def resume(self):
        self.paused = False
        print("▶️ Resumed")

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)