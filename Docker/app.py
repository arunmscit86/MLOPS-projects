
from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Get application directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained ML model
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")

except FileNotFoundError:
    print("Error: model.pkl file not found!")
    raise


# Home route
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Machine Learning Prediction API is running!",
        "status": "success"
    })


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON request
        data = request.get_json()

        # Validate input
        if not data or "features" not in data:
            return jsonify({
                "error": "Please provide features in JSON format"
            }), 400

        # Convert input into NumPy array
        features = np.array(data["features"], dtype=float)

        # Validate input
        if features.ndim != 1 or features.size == 0:
            return jsonify({
                "error": "Features must be a non-empty one-dimensional array"
            }), 400

        if not np.all(np.isfinite(features)):
            return jsonify({
                "error": "Features must contain only finite numbers"
            }), 400

        # Reshape input for ML model
        features = features.reshape(1, -1)

        # Generate prediction
        prediction = model.predict(features)

        # Return prediction
        return jsonify({
            "prediction": prediction.tolist(),
            "status": "success"
        })

    except (TypeError, ValueError) as e:
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 400

    except Exception as e:
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 500


# Run Flask application
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
