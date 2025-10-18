from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
from drowsiness_detector import DrowsinessDetector

app = Flask(__name__)
CORS(app)
detector = DrowsinessDetector()

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "message": "Drowsiness Detection API is running",
        "status": "ok"
    }), 200

@app.route('/detect-drowsiness', methods=['POST'])
def detect_drowsiness():
    try:
        # Check for image in request
        if 'image' in request.files:  # File upload
            file = request.files['image']
            
            # Read and decode the image
            img_bytes = file.read()
            img_array = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        elif 'image' in request.json:  # Base64 encoded image
            image_base64 = request.json['image']
            image_bytes = base64.b64decode(image_base64)
            
            # Convert bytes to NumPy array
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        else:
            return jsonify({"error": "No image provided"}), 400

        # Validate the decoded frame
        if frame is None:
            return jsonify({"error": "Invalid image"}), 400
        
        # Perform drowsiness detection
        results, alerts = detector.detect_drowsiness(frame)

        # Build the response
        response = {
            "drowsiness_results": results,
            "alerts": alerts
        }

        return jsonify(response), 200

    except Exception as e:
        print(f"Error in drowsiness detection: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
