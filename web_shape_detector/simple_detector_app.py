from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import threading
import time

app = Flask(__name__)


class SimpleDetector:
    def __init__(self):
        self.counters = {'B1': 0, 'B2': 0, 'B3': 0}
        self.running = False
        self.frame = None
        self.lock = threading.Lock()

    def start(self):
        self.running = True
        threading.Thread(target=self._process, daemon=True).start()

    def _process(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        while self.running:
            ret, frame = cap.read()
            if ret:
                # Simple shape detection using contours
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                edges = cv2.Canny(blurred, 50, 150)
                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                # Draw on frame
                display = frame.copy()

                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area < 1000:  # Ignore small noise
                        continue

                    peri = cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
                    vertices = len(approx)
                    x, y, w, h = cv2.boundingRect(contour)

                    # Triangle (3 vertices)
                    if vertices == 3:
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 3)
                        cv2.putText(display, "B1", (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        with self.lock:
                            self.counters['B1'] += 1

                    # Square/Rectangle (4 vertices)
                    elif vertices == 4:
                        cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 3)
                        cv2.putText(display, "B3", (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                        with self.lock:
                            self.counters['B3'] += 1

                    # Circle (many vertices)
                    elif vertices > 6:
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 3)
                        cv2.putText(display, "B2", (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        with self.lock:
                            self.counters['B2'] += 1

                # Add counter display
                y_offset = 30
                cv2.putText(display, f"B1: {self.counters['B1']}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(display, f"B2: {self.counters['B2']}", (10, y_offset + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(display, f"B3: {self.counters['B3']}", (10, y_offset + 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

                # Encode
                _, jpeg = cv2.imencode('.jpg', display)
                with self.lock:
                    self.frame = jpeg.tobytes()

        cap.release()

    def get_frame(self):
        with self.lock:
            return self.frame

    def reset(self):
        with self.lock:
            self.counters = {'B1': 0, 'B2': 0, 'B3': 0}


detector = SimpleDetector()


@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>PP Bag Counter Tolagaon</title>
        <style>
            body { margin:0; padding:0; background:#000; color:white; font-family:Arial; }
            .top-bar {
                background: #222;
                padding: 5px 10px;
                display: flex;
                align-items: center;
                gap: 15px;
                font-size: 14px;
                border-bottom: 1px solid #444;
            }
            .video-container {
                width: 100vw;
                height: calc(100vh - 40px);
            }
            img { width:100%; height:100%; object-fit:contain; }
            .counter { background:#333; padding:2px 8px; border-radius:12px; }
            button {
                background:#444;
                border:none;
                color:white;
                padding:3px 12px;
                border-radius:4px;
                cursor:pointer;
            }
            .reset { background:#dc3545; }
        </style>
    </head>
    <body>
        <div class="top-bar">
            <span>📅 <span id="date"></span></span>
            <span>🚗 <input type="text" placeholder="#" style="width:60px;"></span>
            <span>🔺 B1 <span class="counter" id="b1">0</span></span>
            <span>⭕ B2 <span class="counter" id="b2">0</span></span>
            <span>🟦 B3 <span class="counter" id="b3">0</span></span>
            <span>📊 <span id="total">0</span></span>
            <span>⚖️ <span id="weight">0kg</span></span>
            <button id="resetBtn" class="reset">RESET</button>
        </div>
        <div class="video-container">
            <img src="/video_feed" id="video">
        </div>

        <script>
            function updateDate() {
                const d = new Date();
                document.getElementById('date').textContent = 
                    d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0');
            }
            updateDate();

            function updateCounters() {
                fetch('/api/counters')
                    .then(r=>r.json())
                    .then(data=>{
                        document.getElementById('b1').textContent = data.B1;
                        document.getElementById('b2').textContent = data.B2;
                        document.getElementById('b3').textContent = data.B3;
                        let total = data.B1 + data.B2 + data.B3;
                        document.getElementById('total').textContent = total;
                        document.getElementById('weight').textContent = (total*60)+'kg';
                    });
            }

            document.getElementById('resetBtn').onclick = function() {
                fetch('/api/reset', {method:'POST'}).then(()=>updateCounters());
            };

            setInterval(updateCounters, 500);
        </script>
    </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            frame = detector.get_frame()
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/counters')
def get_counters():
    return jsonify(detector.counters)


@app.route('/api/reset', methods=['POST'])
def reset():
    detector.reset()
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    detector.start()
    print("\n🌐 Server running at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
