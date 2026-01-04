"""
Predict Diabetic Retinopathy Severity from Retinal Images
Loads trained model and makes predictions on new images
"""

import os
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from features import extract_features_from_image


# Class labels mapping
CLASS_NAMES = {
    0: 'No DR',
    1: 'Mild',
    2: 'Moderate',
    3: 'Severe',
    4: 'Proliferative'
}


def load_trained_model(model_path='retinopathy_model.h5'):
    """
    Load the trained neural network model
    
    Args:
        model_path (str): Path to the saved model file
    
    Returns:
        keras.models.Sequential: Loaded model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    model = load_model(model_path)
    return model


def load_feature_scaler(scaler_path='feature_scaler.pkl'):
    """
    Load the StandardScaler used during training
    Used to normalize features in the same way as training data
    
    Args:
        scaler_path (str): Path to the saved scaler pickle file
    
    Returns:
        sklearn.preprocessing.StandardScaler or None: Scaler object or None if not found
    """
    if not os.path.exists(scaler_path):
        print(f"WARNING: Scaler not found at {scaler_path}")
        print("Features will not be normalized. Results may be suboptimal.\n")
        return None
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    return scaler


def extract_and_prepare_features(image_path, scaler=None):
    """
    Extract handcrafted features from image and normalize
    
    Args:
        image_path (str): Path to the retinal image
        scaler (StandardScaler or None): Fitted scaler for normalization
    
    Returns:
        numpy.ndarray: Extracted and normalized features (shape: 1x4)
    """
    
    # Extract handcrafted features
    features = extract_features_from_image(image_path)
    
    # Convert to numpy array and reshape for prediction
    features = np.array(features, dtype=np.float32).reshape(1, -1)
    
    # Normalize features if scaler is available
    if scaler is not None:
        features = scaler.transform(features)
    
    return features


def predict_severity(image_path, model, scaler=None):
    """
    Predict diabetic retinopathy severity for a retinal image
    
    Args:
        image_path (str): Path to the retinal image
        model (keras.models.Sequential): Trained neural network
        scaler (StandardScaler or None): Feature scaler
    
    Returns:
        dict: Prediction results with severity class and probabilities
    """
    
    # Extract and prepare features
    features = extract_and_prepare_features(image_path, scaler)
    
    # Make prediction
    # Returns probability distribution across 5 classes
    predictions = model.predict(features, verbose=0)
    
    # Get predicted class (highest probability)
    predicted_class = np.argmax(predictions[0])
    predicted_probability = predictions[0][predicted_class]
    
    # Create results dictionary
    results = {
        'predicted_class': predicted_class,
        'predicted_name': CLASS_NAMES[predicted_class],
        'confidence': predicted_probability,
        'probabilities': {CLASS_NAMES[i]: predictions[0][i] for i in range(5)}
    }
    
    return results


def print_prediction_results(image_path, results):
    """
    Print prediction results in human-readable format
    
    Args:
        image_path (str): Path to the input image
        results (dict): Prediction results from predict_severity()
    """
    
    print("\n" + "="*60)
    print("DIABETIC RETINOPATHY SEVERITY PREDICTION")
    print("="*60)
    
    print(f"\nImage: {image_path}")
    print(f"\nPredicted Severity: {results['predicted_name'].upper()}")
    print(f"Confidence: {results['confidence']*100:.2f}%")
    
    print("\nProbability Distribution:")
    print("-" * 40)
    
    # Sort probabilities by class
    for severity_level in range(5):
        class_name = CLASS_NAMES[severity_level]
        probability = results['probabilities'][class_name]
        
        # Create a simple bar chart
        bar_length = int(probability * 30)
        bar = "█" * bar_length
        
        print(f"{class_name:15} | {bar:30} | {probability*100:6.2f}%")
    
    print("\n" + "="*60)


def predict_from_image(image_path):
    """
    Main prediction function: Load model, extract features, predict, display results
    
    Args:
        image_path (str): Path to the retinal image
    """
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"ERROR: Image not found at {image_path}")
        return None
    
    try:
        # Load trained model
        print("Loading trained model...")
        model = load_trained_model('retinopathy_model.h5')
        
        # Load feature scaler (optional but recommended)
        scaler = load_feature_scaler('feature_scaler.pkl')
        
        # Make prediction
        print("Extracting features and making prediction...")
        results = predict_severity(image_path, model, scaler)
        
        # Display results
        print_prediction_results(image_path, results)
        
        return results
    
    except Exception as e:
        print(f"ERROR during prediction: {e}")
        return None


def batch_predict(image_paths):
    """
    Predict severity for multiple images
    
    Args:
        image_paths (list): List of image file paths
    
    Returns:
        list: List of prediction results
    """
    
    print("Loading trained model...")
    model = load_trained_model('retinopathy_model.h5')
    scaler = load_feature_scaler('feature_scaler.pkl')
    
    all_results = []
    
    for i, image_path in enumerate(image_paths):
        print(f"\n[{i+1}/{len(image_paths)}] Processing: {image_path}")
        
        try:
            results = predict_severity(image_path, model, scaler)
            all_results.append({
                'image': image_path,
                'results': results
            })
            print(f"  → Predicted: {results['predicted_name']} (Confidence: {results['confidence']*100:.2f}%)")
        
        except Exception as e:
            print(f"  → ERROR: {e}")
            all_results.append({
                'image': image_path,
                'results': None
            })
    
    return all_results


# Example usage
if __name__ == '__main__':
    import sys
    
    print("\n" + "="*60)
    print("DIABETIC RETINOPATHY SEVERITY PREDICTION SYSTEM")
    print("="*60)
    
    # Default test image (my_test.png in current folder)
    default_test_image = 'my_test.png'
    
    # Prompt user for image path
    print(f"\nDefault test image available: {default_test_image}")
    user_input = input("Enter retinal image path (or press Enter to use default): ").strip()
    
    # Use default if no input provided
    if not user_input:
        image_path = default_test_image
        print(f"Using default image: {image_path}")
    else:
        image_path = user_input
    
    if not image_path:
        print("ERROR: No image path provided.")
        sys.exit(1)
    
    # Make prediction
    print("\nProcessing...")
    predict_from_image(image_path)
