import cv2
import threading
import time
from ultimate_shape_detector_v2 import UltimateShapeDetectorV2   # adjust import as needed

class ShapeDetectorWorker:
    def __init__(self):
        self.detector = UltimateShapeDetectorV2()
        self.running = False
        self.paused = False
        self.thread = None
        self.lock = threading.Lock()
        self.last_frame = None
        self.counters = {'B1': 0, 'B2': 0, 'B3': 0}
        self.settings = self.detector.settings   # reference

    def start(self):
        if self.thread is None or not self.thread.is_alive():
            self.running = True
            self.paused = False
            self.thread = threading.Thread(target=self._run)
            self.thread.daemon = True
            self.thread.start()

    def stop(self):
        self.running = False
        self.paused = False
        if self.thread:
            self.thread.join(timeout=2)

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def _run(self):
        cap = cv2.VideoCapture(0)   # or however you open the camera
        # ... (same camera setup as in ultimate_shape_detector_v2.run)
        while self.running:
            if not self.paused:
                ret, frame = cap.read()
                if ret:
                    # Process frame through your detector
                    # (You need to integrate the detector logic here)
                    # For simplicity, we'll call a method that processes and returns annotated frame
                    processed_frame = self.detector.process_frame(frame)
                    # Update counters from detector
                    with self.lock:
                        self.counters = self.detector.counters.copy()
                    # Encode frame to JPEG
                    ret, jpeg = cv2.imencode('.jpg', processed_frame)
                    self.last_frame = jpeg.tobytes()
            else:
                # When paused, just sleep a little to avoid busy loop
                time.sleep(0.1)
        cap.release()

    def get_frame(self):
        with self.lock:
            return self.last_frame

    def reset_counters(self):
        self.detector.counters = {'B1': 0, 'B2': 0, 'B3': 0}
        with self.lock:
            self.counters = self.detector.counters.copy()