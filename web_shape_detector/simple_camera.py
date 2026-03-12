import cv2
from flask import Flask, Response
import threading
import time

app = Flask(__name__)


class SimpleCamera:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.running = False
        self.thread = None
        self.frame_count = 0

    def start(self):
        print("=" * 50)
        print("SIMPLE CAMERA TEST")
        print("=" * 50)
        print("Opening camera...")

        # Try multiple camera backends
        for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            self.cap = cv2.VideoCapture(0, backend)
            if self.cap.isOpened():
                print(f"✅ Camera opened with backend: {backend}")
                break

        if not self.cap or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if self.cap.isOpened():
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            self.running = True
            self.thread = threading.Thread(target=self._capture)
            self.thread.daemon = True
            self.thread.start()
            print("✅ Camera thread started")
            return True
        else:
            print("❌ Camera failed to open")
            return False

    def _capture(self):
        print("📹 Capture loop started")
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame_count += 1

                # Add text to show it's working
                h, w = frame.shape[:2]

                # Draw test pattern
                cv2.putText(frame, f"SIMPLE TEST MODE", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"Frame: {self.frame_count}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Draw a box to show it's working
                cv2.rectangle(frame, (50, 50), (200, 200), (255, 0, 0), 2)

                # Convert to JPEG
                ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    self.frame = jpeg.tobytes()

                if self.frame_count % 30 == 0:
                    print(f"📸 Captured {self.frame_count} frames")
            else:
                print("⚠️ Failed to capture frame")
                time.sleep(0.1)

    def get_frame(self):
        return self.frame

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        print("📹 Camera stopped")


# Create camera instance
camera = SimpleCamera()


@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Camera Test</title>
        <style>
            body {
                margin: 0;
                padding: 20px;
                background: #1a1a1a;
                color: white;
                font-family: Arial;
            }
            .container {
                max-width: 800px;
                margin: 0 auto;
                text-align: center;
            }
            img {
                width: 100%;
                border: 2px solid #333;
                border-radius: 5px;
            }
            .status {
                margin: 10px;
                padding: 10px;
                background: #333;
                border-radius: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📹 Simple Camera Test</h1>
            <div class="status">Testing camera feed...</div>
            <img src="/video_feed" alt="Camera Feed">
            <p>If you see this page but no video, the camera is not working</p>
        </div>
    </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    def generate():
        print("📡 Video feed requested")
        while True:
            frame = camera.get_frame()
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                # Send a placeholder if no frame
                time.sleep(0.1)

    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    try:
        if camera.start():
            print("\n" + "=" * 50)
            print("✅ SERVER RUNNING")
            print("=" * 50)
            print("🌐 Open this URL in your browser:")
            print("   http://127.0.0.1:5000")
            print("\n⚠️  Press Ctrl+C to stop")
            print("=" * 50 + "\n")

            app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
        else:
            print("❌ Failed to start camera")
    except KeyboardInterrupt:
        print("\n👋 Stopping...")
    finally:
        camera.stop()