from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Define the path to the model and scaler files
MODEL_PATH = 'logistic_regression_model.joblib'
SCALER_PATH = 'scaler.joblib'

# Load the trained model and scaler
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    print(f"Scaler loaded from {SCALER_PATH}")
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    model = None
    scaler = None

# Define the selected features in the correct order for scaling and prediction
# This list must match the 'selected_features' used during training
SELECTED_FEATURES = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']

@app.route('/')
def index():
    return render_template('index.html', prediction_text="")

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return render_template('index.html', prediction_text="Error: Model or scaler not loaded.")

    try:
        # Retrieve form data
        data = []
        for feature in SELECTED_FEATURES:
            data.append(float(request.form[feature]))

        # Convert to numpy array and reshape for prediction
        features = np.array(data).reshape(1, -1)

        # Scale the input features
        scaled_features = scaler.transform(features)

        # Make prediction
        prediction = model.predict(scaled_features)[0]

        # Convert numerical prediction to human-readable string
        if prediction == 0:
            prediction_text = 'Diagnosis: Malignant'
        else:
            prediction_text = 'Diagnosis: Benign'

        return render_template('index.html', prediction_text=prediction_text)

    except ValueError:
        return render_template('index.html', prediction_text="Error: Please enter valid numerical values for all fields.")
    except Exception as e:
        return render_template('index.html', prediction_text=f"An unexpected error occurred: {e}")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=10000)
