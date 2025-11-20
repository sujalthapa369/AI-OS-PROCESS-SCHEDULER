from src.data_loader import load_data, preprocess_data
from src.train_model import train_model, evaluate_model

filepath = r"C:\Users\thapa\Desktop\Phase1\Phase1\process_scheduling_data12.csv"
df = load_data(filepath)
X_train, X_test, y_train, y_test, le = preprocess_data(df)
clf = train_model(X_train, y_train)
acc = evaluate_model(clf, X_test, y_test, le)
print(f"FINAL ACCURACY: {acc}")
