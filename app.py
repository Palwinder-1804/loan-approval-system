from flask import Flask, request, jsonify
import numpy as np
import joblib

app = Flask(__name__)

# Load model with joblib
model = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        input_data = np.array(data["features"]).reshape(1, -1)
        prediction = model.predict(input_data)[0]
        return jsonify({"prediction": int(prediction)})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
