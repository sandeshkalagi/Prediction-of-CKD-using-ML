import joblib
import numpy as np

# Load the new, reliable model and scaler
try:
    model = joblib.load('new_model.pkl')
    scaler = joblib.load('scaler.pkl')
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    model = None
    scaler = None

def recondation_fn(features_list):
    """
    This function takes a list of 24 raw features, scales them,
    and returns both the prediction and the probabilities.
    """
    if model is None or scaler is None:
        # Return a value that indicates an error
        return None, [0, 0] 

    # Convert to a NumPy array for scaling
    features_array = np.array(features_list).reshape(1, -1)
    
    # Scale the features using the loaded scaler
    scaled_features = scaler.transform(features_array)
    
    # Get the raw prediction (0 or 1)
    prediction = model.predict(scaled_features)
    
    # Get the probabilities for each class (e.g., [0.95, 0.05])
    probabilities = model.predict_proba(scaled_features)[0]
    
    # Return both items
    return prediction, probabilities

