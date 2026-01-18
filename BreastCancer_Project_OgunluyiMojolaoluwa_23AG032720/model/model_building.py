import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# --- 1. SETUP PATHS ---
# This ensures we always find the files, no matter where the terminal is open
current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, 'data.csv')
model_save_path = os.path.join(current_dir, 'breast_cancer_model.pkl')

# --- 2. LOAD DATA ---
try:
    df = pd.read_csv(csv_path)
    print("Success: Dataset loaded!")
except FileNotFoundError:
    print(f"Error: Could not find data.csv at {csv_path}")
    print("Please make sure the dataset is in the /model/ folder and named 'data.csv'")
    exit()

# --- 3. PREPROCESSING ---
# Select Features
features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
target = 'diagnosis'

# Check if columns exist
if not all(col in df.columns for col in features):
    print("Error: The dataset does not contain the required columns.")
    exit()

X = df[features]
y = df[target]

# Encode Target (M -> 1, B -> 0)
# M = Malignant (Cancerous), B = Benign (Safe)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y) 
# Note: Usually M=1, B=0. verify:
print(f"Classes: {label_encoder.classes_}") # Should print ['B' 'M']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. CREATE PIPELINE (The Fix) ---
# We bundle Scaling and Modeling into one object.
# SVM *requires* scaling to work well.
pipeline = Pipeline([
    ('scaler', StandardScaler()),      # Step 1: Scale data
    ('svm', SVC(kernel='linear', probability=True, random_state=42)) # Step 2: Predict
])

# --- 5. TRAIN MODEL ---
print("Training the model...")
pipeline.fit(X_train, y_train)

# --- 6. EVALUATE ---
predictions = pipeline.predict(X_test)
print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
print("Classification Report:")
print(classification_report(y_test, predictions, target_names=['Benign', 'Malignant']))

# --- 7. SAVE MODEL ---
joblib.dump(pipeline, model_save_path)
print(f"\nSuccess! Pipeline saved to: {model_save_path}")

# --- 8. VERIFY RELOAD ---
loaded_model = joblib.load(model_save_path)
print("Verification: Model reloaded successfully.")