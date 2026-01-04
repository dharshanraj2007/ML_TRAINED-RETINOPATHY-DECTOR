"""
Handcrafted Feature Extraction for Retinal Images
Extracts texture and intensity features without using deep learning models
"""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage import exposure


def read_and_preprocess_image(image_path):
    """
    Read image from file and convert to grayscale
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        numpy.ndarray: Grayscale image
    """
    # Read image in color
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Convert BGR to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    return gray_image


def resize_image(image, size=(128, 128)):
    """
    Resize image to fixed dimensions
    
    Args:
        image (numpy.ndarray): Input image
        size (tuple): Target size (height, width)
    
    Returns:
        numpy.ndarray: Resized image
    """
    resized = cv2.resize(image, (size[1], size[0]))
    return resized


def apply_histogram_equalization(image):
    """
    Apply histogram equalization to enhance contrast
    
    Args:
        image (numpy.ndarray): Input grayscale image
    
    Returns:
        numpy.ndarray: Histogram equalized image
    """
    equalized = cv2.equalizeHist(image)
    return equalized


def extract_intensity_features(image):
    """
    Extract basic intensity-based features
    
    Args:
        image (numpy.ndarray): Input grayscale image
    
    Returns:
        dict: Dictionary with intensity features
    """
    # Calculate mean intensity (average brightness)
    mean_intensity = np.mean(image)
    
    # Calculate standard deviation (measure of contrast)
    std_intensity = np.std(image)
    
    features = {
        'mean_intensity': mean_intensity,
        'std_intensity': std_intensity
    }
    
    return features


def extract_glcm_texture_features(image):
    """
    Extract GLCM (Gray Level Co-occurrence Matrix) texture features
    These features capture the spatial relationship between pixels
    
    Args:
        image (numpy.ndarray): Input grayscale image
    
    Returns:
        dict: Dictionary with GLCM texture features
    """
    # Normalize image to 0-255 range (required for GLCM)
    image_normalized = ((image - image.min()) / 
                        (image.max() - image.min()) * 255).astype(np.uint8)
    
    # Reduce intensity levels to 32 to speed up GLCM computation
    # (fewer levels = faster computation but less detail)
    image_reduced = (image_normalized // 8).astype(np.uint8)
    
    # Compute GLCM using 4 directions at distance 1
    # Directions: [0°, 45°, 90°, 135°]
    glcm = graycomatrix(
        image_reduced,
        distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=32,
        symmetric=True,
        normed=True
    )
    
    # Extract contrast feature (measures local variation in intensity)
    contrast = np.mean(graycoprops(glcm, 'contrast'))
    
    # Extract energy feature (measures uniformity/orderliness)
    energy = np.mean(graycoprops(glcm, 'energy'))
    
    features = {
        'glcm_contrast': contrast,
        'glcm_energy': energy
    }
    
    return features


def extract_features_from_image(image_path):
    """
    Complete pipeline to extract all features from a retinal image
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        list: List of feature values in order:
              [mean_intensity, std_intensity, glcm_contrast, glcm_energy]
    """
    # Step 1: Read and convert to grayscale
    gray_image = read_and_preprocess_image(image_path)
    
    # Step 2: Resize to 128x128
    resized_image = resize_image(gray_image, size=(128, 128))
    
    # Step 3: Apply histogram equalization
    equalized_image = apply_histogram_equalization(resized_image)
    
    # Step 4: Extract intensity features
    intensity_features = extract_intensity_features(equalized_image)
    
    # Step 5: Extract GLCM texture features
    texture_features = extract_glcm_texture_features(equalized_image)
    
    # Step 6: Combine all features into a single list
    feature_list = [
        intensity_features['mean_intensity'],
        intensity_features['std_intensity'],
        texture_features['glcm_contrast'],
        texture_features['glcm_energy']
    ]
    
    return feature_list


def extract_features_batch(image_paths):
    """
    Extract features from multiple images
    
    Args:
        image_paths (list): List of image file paths
    
    Returns:
        list: List of feature lists, one per image
    """
    all_features = []
    
    for i, image_path in enumerate(image_paths):
        try:
            features = extract_features_from_image(image_path)
            all_features.append(features)
            
            # Print progress
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} images...")
        
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    
    return all_features


# Example usage
if __name__ == '__main__':
    # Single image example
    try:
        image_file = 'example_image.png'  # Replace with actual image path
        features = extract_features_from_image(image_file)
        
        print("Extracted Features:")
        print(f"  Mean Intensity: {features[0]:.2f}")
        print(f"  Std Intensity: {features[1]:.2f}")
        print(f"  GLCM Contrast: {features[2]:.2f}")
        print(f"  GLCM Energy: {features[3]:.2f}")
    
    except FileNotFoundError:
        print("Please provide a valid image path")
