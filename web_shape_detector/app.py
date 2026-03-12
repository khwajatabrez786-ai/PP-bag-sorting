from flask import Flask, render_template, Response, jsonify, request
from web_detector_worker import ShapeDetectorWorker
import time

app = Flask(__name__)

print("\n" + "=" * 60)
print("🏭 PP BAG COUNTER - Tolagaon Plant")
print("=" * 60)

# Create detector worker
detector = ShapeDetectorWorker()
detector.start()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            frame = detector.get_frame()
            if frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                # Small delay when no frame
                time.sleep(0.01)

    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/counters')
def get_counters():
    return jsonify(detector.counters)


@app.route('/api/reset', methods=['POST'])
def reset_counters():
    detector.reset_counters()
    return jsonify({'status': 'ok', 'counters': detector.counters})


@app.route('/api/startstop', methods=['POST'])
def toggle_startstop():
    data = request.get_json()
    if data.get('run', True):
        detector.resume()
    else:
        detector.pause()
    return jsonify({'running': not detector.paused})


if __name__ == '__main__':
    try:
        print("\n📡 Server running at http://127.0.0.1:5000\n")
        app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
    finally:
        detector.stop()
        print("\n👋 Server stopped")