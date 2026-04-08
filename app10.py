from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("sales_model.pkl", "rb"))

@app.route("/")
def home():
    return "Sales Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    tv = data["TV"]
    radio = data["Radio"]
    newspaper = data["Newspaper"]

    features = np.array([[tv, radio, newspaper]])
    prediction = model.predict(features)

    return jsonify({
        "Predicted Sales": round(float(prediction[0]), 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
