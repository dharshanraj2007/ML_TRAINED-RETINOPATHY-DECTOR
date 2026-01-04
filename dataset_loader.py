"""
Dataset Loader for Diabetic Retinopathy Images
Loads images from organized folders and extracts features using features.py
"""

import os
import numpy as np
from features import extract_features_from_image


def load_dataset(dataset_path='dataset'):
    """
    Load all images from dataset folders (0-4) and extract features
    
    Args:
        dataset_path (str): Path to the dataset folder containing subfolders 0-4
    
    Returns:
        tuple: (X, y) where:
            - X (numpy.ndarray): Feature matrix of shape (num_images, num_features)
            - y (numpy.ndarray): Label vector of shape (num_images,)
    """
    
    X = []  # Features list
    y = []  # Labels list
    
    # Check if dataset folder exists
    if not os.path.exists(dataset_path):
        raise ValueError(f"Dataset folder '{dataset_path}' not found")
    
    # Iterate through severity levels 0-4
    for severity_level in range(5):
        folder_path = os.path.join(dataset_path, str(severity_level))
        
        # Check if folder exists for this severity level
        if not os.path.exists(folder_path):
            print(f"WARNING: Folder '{folder_path}' not found. Skipping...")
            continue
        
        print(f"\nProcessing severity level {severity_level}...")
        
        # Get all image files in the folder
        image_files = os.listdir(folder_path)
        print(f"Found {len(image_files)} images")
        
        # Process each image
        processed_count = 0
        for image_file in image_files:
            image_path = os.path.join(folder_path, image_file)
            
            # Skip if not a file
            if not os.path.isfile(image_path):
                continue
            
            try:
                # Extract features from the image
                features = extract_features_from_image(image_path)
                
                # Add features to X and label to y
                X.append(features)
                y.append(severity_level)
                
                processed_count += 1
                
                # Print progress every 100 images
                if processed_count % 100 == 0:
                    print(f"  Processed {processed_count} images...")
            
            except Exception as e:
                print(f"  ERROR processing {image_file}: {e}")
        
        print(f"  Successfully processed: {processed_count} images")
    
    # Convert lists to numpy arrays
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    
    # Print summary statistics
    print("\n" + "="*50)
    print("DATASET LOADING COMPLETE")
    print("="*50)
    print(f"Total images loaded: {X.shape[0]}")
    print(f"Number of features per image: {X.shape[1]}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Class distribution:")
    
    # Show count for each class
    for severity_level in range(5):
        count = np.sum(y == severity_level)
        if count > 0:
            percentage = (count / len(y)) * 100
            print(f"  Severity {severity_level}: {count} images ({percentage:.1f}%)")
    
    return X, y


def get_feature_names():
    """
    Return the names of extracted features
    
    Returns:
        list: List of feature names in order
    """
    feature_names = [
        'mean_intensity',
        'std_intensity',
        'glcm_contrast',
        'glcm_energy'
    ]
    return feature_names


def get_class_names():
    """
    Return the names of severity classes
    
    Returns:
        dict: Mapping of severity level to disease name
    """
    class_names = {
        0: 'No DR (No Diabetic Retinopathy)',
        1: 'Mild',
        2: 'Moderate',
        3: 'Severe',
        4: 'Proliferate DR'
    }
    return class_names


# Example usage
if __name__ == '__main__':
    print("Loading diabetic retinopathy dataset...\n")
    
    try:
        # Load dataset
        X, y = load_dataset('dataset')
        
        # Get metadata
        feature_names = get_feature_names()
        class_names = get_class_names()
        
        print("\nFeature names:")
        for i, name in enumerate(feature_names):
            print(f"  {i}: {name}")
        
        print("\nClass names:")
        for severity, name in class_names.items():
            print(f"  {severity}: {name}")
        
        # Print sample features
        print("\nSample features from first image:")
        for i, feature_value in enumerate(X[0]):
            print(f"  {feature_names[i]}: {feature_value:.4f}")
    
    except Exception as e:
        print(f"Error: {e}")
