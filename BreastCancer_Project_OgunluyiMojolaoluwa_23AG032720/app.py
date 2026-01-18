from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load the model pipeline
# Using robust path handling
model_path = os.path.join(os.path.dirname(__file__), 'model', 'breast_cancer_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Get floats from form
            radius_mean = float(request.form['radius_mean'])
            texture_mean = float(request.form['texture_mean'])
            perimeter_mean = float(request.form['perimeter_mean'])
            area_mean = float(request.form['area_mean'])
            smoothness_mean = float(request.form['smoothness_mean'])

            # 2. Prepare Data Frame
            # We must use a DataFrame with correct column names so the Pipeline accepts it
            input_data = pd.DataFrame([[radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean]],
                                      columns=['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean'])

            # 3. Predict
            # 0 = Benign, 1 = Malignant
            prediction = model.predict(input_data)[0]
            
            # 4. Format Result
            if prediction == 1:
                result_text = "MALIGNANT (Cancerous)"
                result_class = "danger" # Red color
            else:
                result_text = "BENIGN (Safe)"
                result_class = "safe"   # Green color

            return render_template('index.html', 
                                   prediction_text=result_text, 
                                   result_class=result_class)
        
        except Exception as e:
            return render_template('index.html', prediction_text=f"Error: {str(e)}", result_class="neutral")

if __name__ == "__main__":
    app.run(debug=True)