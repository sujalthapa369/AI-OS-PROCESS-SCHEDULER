from flask import Flask, render_template, request, jsonify, send_from_directory, send_file
import os
import sys
import pandas as pd
import json
import io

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.predict_scheduler import load_trained_model, predict_scheduler
from src.simulation import simulate_fcfs, simulate_sjf, simulate_priority, simulate_rr, generate_gantt_data
from src.system_monitor import get_running_processes

app = Flask(__name__)

# Load model on startup
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
clf, le = load_trained_model(MODEL_DIR)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    if not clf or not le:
        return render_template('index.html', prediction="Error: Model not loaded.")
    
    try:
        arrival_time = float(request.form['arrival_time'])
        burst_time = float(request.form['burst_time'])
        priority = int(request.form['priority'])
        io_wait_time = float(request.form['io_wait_time'])
        
        features = {
            'arrival_time': arrival_time,
            'burst_time': burst_time,
            'priority': priority,
            'io_wait_time': io_wait_time
        }
        
        prediction = predict_scheduler(clf, le, features)
        return render_template('index.html', prediction=prediction[0])
        
    except Exception as e:
        return render_template('index.html', prediction=f"Error: {str(e)}")

@app.route('/simulate', methods=['POST'])
def simulate():
    try:
        data = request.get_json()
        processes = data.get('processes', [])
        print(f"Simulating {len(processes)} processes: {processes}")
        
        # Run simulations
        fcfs_schedule = simulate_fcfs(processes)
        sjf_schedule = simulate_sjf(processes)
        priority_schedule = simulate_priority(processes)
        rr_schedule = simulate_rr(processes)
        
        # Prepare data for Gantt charts
        response = {
            'FCFS': generate_gantt_data(fcfs_schedule),
            'SJF': generate_gantt_data(sjf_schedule),
            'Priority': generate_gantt_data(priority_schedule),
            'RR': generate_gantt_data(rr_schedule)
        }
        
        return jsonify(response)
    except Exception as e:
        print(f"Simulation Error: {e}")
        return jsonify({'error': str(e)}), 400

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file:
        try:
            df = pd.read_csv(file)
            required_cols = ['arrival_time', 'burst_time', 'priority', 'io_wait_time']
            
            if not all(col in df.columns for col in required_cols):
                return jsonify({'error': f'Missing columns. Required: {required_cols}'}), 400
                
            # Predict
            predictions = predict_scheduler(clf, le, df[required_cols].to_dict('records'))
            df['Predicted_Scheduler'] = predictions
            
            # Return JSON for table display
            return jsonify(df.to_dict(orient='records'))
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500

@app.route('/realtime_processes', methods=['GET'])
def realtime_processes():
    try:
        processes = get_running_processes(limit=15)
        # Predict best scheduler for each process
        predictions = predict_scheduler(clf, le, processes)
        
        for i, p in enumerate(processes):
            p['predicted_scheduler'] = predictions[i]
            
        return jsonify(processes)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/metrics')
def get_metrics():
    try:
        with open(os.path.join(STATIC_DIR, 'model_metrics.json'), 'r') as f:
            data = json.load(f)
        return jsonify(data)
    except FileNotFoundError:
        return jsonify({'error': 'Metrics not found'}), 404

if __name__ == '__main__':
    app.run(debug=True)
