from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

# === Model paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "../models")

academic_model_path = os.path.join(MODEL_DIR, "academic_regression_model.pkl")
placement_model_path = os.path.join(MODEL_DIR, "placement_classification_model.pkl")

# === Load models ===
try:
    academic_model = joblib.load(academic_model_path)
    placement_model = joblib.load(placement_model_path)
    print("✅ Models loaded successfully!")
except Exception as e:
    print("❌ Error loading models:", e)

@app.route("/")
def home():
    return jsonify({
        "message": "Welcome to the Academic & Placement Prediction API 🎯",
        "routes": {
            "/predict/academic": "POST - Predict academic score",
            "/predict/placement": "POST - Predict placement chance"
        }
    })

@app.route("/predict/academic", methods=["POST"])
def predict_academic():
    try:
        data = request.json
        df = pd.DataFrame([data])
        prediction = academic_model.predict(df)[0]
        return jsonify({"predicted_score": round(float(prediction), 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/predict/placement", methods=["POST"])
def predict_placement():
    try:
        data = request.json
        df = pd.DataFrame([data])
        prediction = placement_model.predict(df)[0]
        probability = placement_model.predict_proba(df)[0][1]
        return jsonify({
            "placement_status": "Placed" if prediction == 1 else "Not Placed",
            "placement_probability": round(float(probability), 2)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    # Bind to all interfaces, not just 127.0.0.1
    app.run(host="0.0.0.0", port=5000, debug=True)
