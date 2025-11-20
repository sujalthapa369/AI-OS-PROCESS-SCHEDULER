import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_data(filepath):
    """
    Loads the dataset from the given filepath.
    """
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

def preprocess_data(df):
    """
    Preprocesses the data: selects features, encodes target, splits into train/test.
    """
    # Select features and target
    features = ['arrival_time', 'burst_time', 'priority', 'io_wait_time']
    target = 'scheduler_type'
    
    X = df[features]
    y = df[target]
    
    # Encode target labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test, le

if __name__ == "__main__":
    # Test the data loader
    # Adjust path as needed for testing
    filepath = r"C:\Users\thapa\Desktop\Phase1\Phase1\process_scheduling_data12.csv"
    df = load_data(filepath)
    if df is not None:
        X_train, X_test, y_train, y_test, le = preprocess_data(df)
        print("Data loaded and preprocessed successfully.")
        print(f"Training set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        print(f"Classes: {le.classes_}")
