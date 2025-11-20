import os
from src.data_loader import load_data, preprocess_data
from src.train_model import train_model, evaluate_model, save_model
from src.predict_scheduler import load_trained_model, predict_scheduler

def main():
    # Configuration
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(os.path.dirname(base_dir), "process_scheduling_data12.csv") # Assuming data is in parent dir as per user path
    # If data is in ai_os_scheduler/data, adjust accordingly. 
    # Based on user request: C:\Users\thapa\Desktop\Phase1\Phase1\process_scheduling_data12.csv
    # And we are in C:\Users\thapa\Desktop\Phase1\Phase1\ai_os_scheduler\main.py
    # So data is in ..\process_scheduling_data12.csv
    
    # Let's use the absolute path provided by user to be safe, or relative to main.py
    data_path = r"C:\Users\thapa\Desktop\Phase1\Phase1\process_scheduling_data12.csv"
    model_dir = os.path.join(base_dir, "models")
    
    print("--- AI OS Process Scheduler ---")
    
    # 1. Load and Preprocess Data
    print("\n[1] Loading and Preprocessing Data...")
    df = load_data(data_path)
    if df is None:
        return
    
    X_train, X_test, y_train, y_test, le = preprocess_data(df)
    print(f"Data loaded. Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # 2. Train Model
    print("\n[2] Training Random Forest Model...")
    clf = train_model(X_train, y_train)
    
    # 3. Evaluate Model
    print("\n[3] Evaluating Model...")
    evaluate_model(clf, X_test, y_test, le)
    
    # 4. Save Model
    print("\n[4] Saving Model...")
    save_model(clf, le, model_dir)
    
    # 5. Demonstration / Prediction
    print("\n[5] Running Sample Predictions...")
    clf_loaded, le_loaded = load_trained_model(model_dir)
    
    if clf_loaded:
        samples = [
            {'arrival_time': 5.0, 'burst_time': 25.0, 'priority': 10, 'io_wait_time': 2.5}, # Likely FCFS or RR?
            {'arrival_time': 10.0, 'burst_time': 2.0, 'priority': 1, 'io_wait_time': 0.5},  # Likely SJF or PRIORITY?
            {'arrival_time': 0.0, 'burst_time': 10.0, 'priority': 8, 'io_wait_time': 1.0}
        ]
        
        predictions = predict_scheduler(clf_loaded, le_loaded, samples)
        
        for i, sample in enumerate(samples):
            print(f"Sample {i+1}: {sample} -> Predicted: {predictions[i]}")

if __name__ == "__main__":
    main()
