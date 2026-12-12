
import os
import joblib
import pandas as pd

from flask import Flask, request, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

MODEL_FILE = "wine_model.pkl"
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "wine-quality/winequality-red.csv"
)


def train_model():
    data = pd.read_csv(DATA_URL, sep=";")

    X = data.drop("quality", axis=1)
    y = data["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(model, MODEL_FILE)

    print("Model training completed.")
    print("Model accuracy:", accuracy)

    return model


if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
else:
    model = train_model()


@app.route("/")
def home():
    return "Wine Quality Prediction API is running on Azure!"


@app.route("/health")
def health():
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    if not data or "features" not in data:
        return jsonify({"error": "Please provide wine features"}), 400

    features = data["features"]

    if not isinstance(features, list) or len(features) != 11:
        return jsonify({
            "error": "Exactly 11 wine features are required"
        }), 400

    try:
        values = [float(value) for value in features]

        prediction = model.predict([values])

        return jsonify({
            "message": "Prediction successful",
            "predicted_quality": int(prediction[0])
        })

    except (TypeError, ValueError):
        return jsonify({"error": "Features must be numeric"}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
