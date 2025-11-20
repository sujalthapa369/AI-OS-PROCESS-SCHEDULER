import os
import sys
import joblib
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

# Fix path to allow imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from ai_os_scheduler.src.data_loader import load_data, preprocess_data

# Try to import XGBoost, install if not available
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    print("XGBoost not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "xgboost"])
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True

def train_models_with_tuning(X_train, y_train):
    """
    Trains multiple classifiers with GridSearchCV for hyperparameter tuning.
    """
    # Scale features for Neural Network and SVM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    models = {}
    
    # Random Forest with tuning
    print("Training Random Forest with hyperparameter tuning...")
    rf_params = {
        'n_estimators': [200, 300],
        'max_depth': [15, 20, 25],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    rf = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        rf_params,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf.best_estimator_
    print(f"Best RF params: {rf.best_params_}")
    print(f"Best RF CV score: {rf.best_score_:.4f}")
    
    # XGBoost with tuning
    print("\nTraining XGBoost with hyperparameter tuning...")
    xgb_params = {
        'n_estimators': [200, 300],
        'max_depth': [5, 7, 9],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }
    xgb = GridSearchCV(
        XGBClassifier(random_state=42, eval_metric='mlogloss', use_label_encoder=False),
        xgb_params,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    xgb.fit(X_train, y_train)
    models['XGBoost'] = xgb.best_estimator_
    print(f"Best XGB params: {xgb.best_params_}")
    print(f"Best XGB CV score: {xgb.best_score_:.4f}")
    
    # Gradient Boosting
    print("\nTraining Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=7,
        subsample=0.8,
        random_state=42
    )
    gb.fit(X_train, y_train)
    models['Gradient Boosting'] = gb
    
    # AdaBoost (new model)
    print("\nTraining AdaBoost...")
    ada = AdaBoostClassifier(
        n_estimators=200,
        learning_rate=1.0,
        random_state=42
    )
    ada.fit(X_train, y_train)
    models['AdaBoost'] = ada
    
    # Neural Network with scaled data
    print("\nTraining Neural Network...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        alpha=0.001,
        batch_size=64,
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=1000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20
    )
    mlp.fit(X_train_scaled, y_train)
    models['Neural Network'] = (mlp, scaler)  # Store with scaler
    
    # SVM with scaled data
    print("\nTraining SVM...")
    svm = SVC(
        kernel='rbf',
        C=100,
        gamma='scale',
        probability=True,
        random_state=42
    )
    svm.fit(X_train_scaled, y_train)
    models['SVM'] = (svm, scaler)  # Store with scaler
    
    return models

def evaluate_and_export(models, X_test, y_test, le, output_dir="ai_os_scheduler/static"):
    """
    Evaluates models and exports metrics to JSON.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Scale test data for models that need it
    scaler = StandardScaler()
    scaler.fit(X_test)  # Fit on test for evaluation
    X_test_scaled = scaler.transform(X_test)
    
    metrics_data = {
        "model_comparison": {
            "models": [],
            "accuracies": []
        },
        "confusion_matrix": {},
        "feature_importance": {},
        "classification_report": {}
    }
    
    results = {}
    print("\n" + "="*70)
    print("MODEL EVALUATION RESULTS")
    print("="*70)
    
    for name, model_data in models.items():
        # Handle models with scalers
        if isinstance(model_data, tuple):
            clf, _ = model_data
            y_pred = clf.predict(X_test_scaled)
        else:
            clf = model_data
            y_pred = clf.predict(X_test)
            
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        metrics_data["model_comparison"]["models"].append(name)
        metrics_data["model_comparison"]["accuracies"].append(float(acc))
        print(f"{name:25s} Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    
    # Find best model
    best_model_name = max(results, key=results.get)
    best_model_data = models[best_model_name]
    
    # Extract model from tuple if needed
    if isinstance(best_model_data, tuple):
        best_model, best_scaler = best_model_data
        y_pred_best = best_model.predict(X_test_scaled)
    else:
        best_model = best_model_data
        best_scaler = None
        y_pred_best = best_model.predict(X_test)
    
    print("="*70)
    print(f"🏆 BEST MODEL: {best_model_name}")
    print(f"📊 ACCURACY: {results[best_model_name]:.4f} ({results[best_model_name]*100:.2f}%)")
    print("="*70)
    
    # Confusion Matrix for Best Model
    cm = confusion_matrix(y_test, y_pred_best)
    metrics_data["confusion_matrix"] = {
        "z": cm.tolist(),
        "x": le.classes_.tolist(),
        "y": le.classes_.tolist(),
        "model": best_model_name
    }
    
    # Classification Report
    report = classification_report(y_test, y_pred_best, target_names=le.classes_, output_dict=True)
    metrics_data["classification_report"] = report
    print("\n📋 Classification Report for Best Model:")
    print(classification_report(y_test, y_pred_best, target_names=le.classes_))
    
    # Feature Importance (if applicable)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        features = ['Arrival Time', 'Burst Time', 'Priority', 'I/O Wait Time']
        indices = np.argsort(importances)[::-1]
        
        metrics_data["feature_importance"] = {
            "features": [features[i] for i in indices],
            "importance": importances[indices].tolist(),
            "model": best_model_name
        }
        
        print("\n📈 Feature Importance:")
        for i in indices:
            print(f"  {features[i]:20s}: {importances[i]:.4f}")
    
    # Save to JSON
    json_path = os.path.join(output_dir, "model_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics_data, f, indent=4)
    print(f"\n💾 Metrics saved to {json_path}")
        
    return best_model_data

def save_model(model_data, le, model_dir="ai_os_scheduler/models"):
    """
    Saves the trained model and label encoder.
    """
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "scheduler_model.pkl")
    le_path = os.path.join(model_dir, "label_encoder.pkl")
    
    joblib.dump(model_data, model_path)
    joblib.dump(le, le_path)
    print(f"\n✅ Best model saved to {model_path}")
    print(f"✅ Label Encoder saved to {le_path}")

if __name__ == "__main__":
    # Adjust path as needed
    filepath = r"C:\Users\thapa\Desktop\Phase1\Phase1\process_scheduling_data12.csv"
    df = load_data(filepath)
    if df is not None:
        X_train, X_test, y_train, y_test, le = preprocess_data(df)
        
        print("="*70)
        print("📊 DATASET INFORMATION")
        print("="*70)
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        print(f"Number of features: {X_train.shape[1]}")
        print(f"Number of classes: {len(le.classes_)}")
        print(f"Classes: {le.classes_}")
        print("\n🚀 Starting model training with hyperparameter tuning...\n")
        
        trained_models = train_models_with_tuning(X_train, y_train)
        best_model = evaluate_and_export(trained_models, X_test, y_test, le)
        
        save_model(best_model, le, model_dir=r"C:\Users\thapa\Desktop\Phase1\Phase1\ai_os_scheduler\models")
        
        print("\n" + "="*70)
        print("✨ TRAINING COMPLETE! ✨")
        print("="*70)
