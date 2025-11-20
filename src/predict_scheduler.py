import os
import joblib
import pandas as pd
import numpy as np

def load_trained_model(model_dir="ai_os_scheduler/models"):
    """
    Loads the trained model and label encoder.
    Handles both simple models and models with scalers (tuple format).
    """
    model_path = os.path.join(model_dir, "scheduler_model.pkl")
    le_path = os.path.join(model_dir, "label_encoder.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(le_path):
        print("Error: Model or Label Encoder not found. Please train the model first.")
        return None, None
        
    model_data = joblib.load(model_path)
    le = joblib.load(le_path)
    return model_data, le

def predict_scheduler(model_data, le, features):
    """
    Predicts the scheduler type for a given set of features.
    features: dict or list of dicts containing 'arrival_time', 'burst_time', 'priority', 'io_wait_time'
    """
    if isinstance(features, dict):
        features = [features]
        
    df = pd.DataFrame(features)
    
    # Ensure correct column order
    cols = ['arrival_time', 'burst_time', 'priority', 'io_wait_time']
    df = df[cols]
    
    # Check if model is a tuple (model + scaler)
    if isinstance(model_data, tuple):
        clf, scaler = model_data
        # Scale the features
        df_scaled = scaler.transform(df)
        prediction_indices = clf.predict(df_scaled)
    else:
        # Simple model without scaler
        clf = model_data
        prediction_indices = clf.predict(df)
    
    predictions = le.inverse_transform(prediction_indices)
    
    return predictions

if __name__ == "__main__":
    # Test prediction
    model_dir = r"C:\Users\thapa\Desktop\Phase1\Phase1\ai_os_scheduler\models"
    model_data, le = load_trained_model(model_dir)
    
    if model_data and le:
        sample_features = {
            'arrival_time': 10.5,
            'burst_time': 15.2,
            'priority': 5,
            'io_wait_time': 1.2
        }
        prediction = predict_scheduler(model_data, le, sample_features)
        print(f"Predicted Scheduler: {prediction[0]}")
