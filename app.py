from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("fraud_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        amount = float(request.form["amount"])
        transaction_type = float(request.form["transaction_type"])
        device_score = float(request.form["device_score"])

        features = np.array([[amount, transaction_type, device_score]])
        prediction = model.predict(features)

        if prediction[0] == 1:
            result = "⚠️ Fraud Transaction Detected"
        else:
            result = "✅ Legitimate Transaction"

        return render_template("index.html", prediction_text=result)

    except:
        return render_template("index.html", prediction_text="Invalid Input")

if __name__ == "__main__":
    app.run(debug=True, port=5000)