"""
Train a Dense Neural Network (MLP) for Diabetic Retinopathy Severity Classification
Uses handcrafted features extracted from retinal images directly from gaussian_filtered_images
"""

import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from features import extract_features_from_image


def prepare_data(X, y, test_size=0.2, random_state=42):
    """
    Prepare data for training: split and normalize
    
    Args:
        X (numpy.ndarray): Feature matrix
        y (numpy.ndarray): Label vector
        test_size (float): Fraction of data to use for testing
        random_state (int): Random seed for reproducibility
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test) normalized with StandardScaler
    """
    
    # Split data into training and testing sets (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Keep class distribution in both sets
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Normalize features using StandardScaler
    # This centers data around mean=0 and scales to std=1
    # Important for neural networks to train efficiently
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler


def build_mlp_model(input_features=4, num_classes=5):
    """
    Build a Multi-Layer Perceptron (Dense Neural Network)
    
    Architecture:
    - Input layer: Takes handcrafted features
    - Hidden layer 1: 64 neurons with ReLU activation
    - Hidden layer 2: 32 neurons with ReLU activation
    - Output layer: 5 neurons with Softmax for multi-class classification
    
    Args:
        input_features (int): Number of input features
        num_classes (int): Number of output classes
    
    Returns:
        keras.Sequential: Compiled neural network model
    """
    
    model = Sequential([
        # First hidden layer: 64 neurons with ReLU activation
        # ReLU (Rectified Linear Unit) helps the network learn non-linear patterns
        Dense(64, activation='relu', input_dim=input_features, name='hidden_1'),
        
        # Second hidden layer: 32 neurons with ReLU activation
        # Smaller layer to progressively reduce dimensionality
        Dense(32, activation='relu', name='hidden_2'),
        
        # Output layer: 5 neurons with Softmax activation
        # Softmax converts outputs to probability distribution (sum = 1)
        # Each neuron represents probability of one severity class
        Dense(num_classes, activation='softmax', name='output')
    ])
    
    return model


def compile_model(model):
    """
    Compile the model with loss function and optimizer
    
    Args:
        model (keras.Sequential): Neural network model to compile
    
    Returns:
        keras.Sequential: Compiled model
    """
    
    # Use Adam optimizer: combines momentum and RMSprop for efficient training
    optimizer = Adam(learning_rate=0.001)
    
    # Categorical crossentropy: standard loss for multi-class classification
    # Measures difference between predicted and true probability distributions
    loss_function = 'categorical_crossentropy'
    
    model.compile(
        optimizer=optimizer,
        loss=loss_function,
        metrics=['accuracy']  # Track accuracy during training
    )
    
    return model


def train_model(model, X_train, y_train, X_test, y_test, epochs=3, batch_size=32):
    """
    Train the neural network
    
    Args:
        model (keras.Sequential): Compiled neural network
        X_train (numpy.ndarray): Training features
        y_train (numpy.ndarray): Training labels (one-hot encoded)
        X_test (numpy.ndarray): Testing features
        y_test (numpy.ndarray): Testing labels (one-hot encoded)
        epochs (int): Number of training epochs
        batch_size (int): Number of samples per batch
    
    Returns:
        keras.callbacks.History: Training history with loss and metrics
    """
    
    print(f"\nTraining model for {epochs} epochs...\n")
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),  # Evaluate on test set each epoch
        verbose=1  # Print progress for each epoch
    )
    
    return history


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance on test set
    
    Args:
        model (keras.Sequential): Trained neural network
        X_test (numpy.ndarray): Testing features
        y_test (numpy.ndarray): Testing labels (one-hot encoded)
    
    Returns:
        tuple: (loss, accuracy) on test set
    """
    
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    
    return loss, accuracy


# Mapping from folder names to numeric class labels
FOLDER_TO_CLASS = {
    'No_DR': 0,
    'Mild': 1,
    'Moderate': 2,
    'Severe': 3,
    'Proliferate_DR': 4
}

# Reverse mapping for display
CLASS_TO_NAME = {
    0: 'No DR',
    1: 'Mild',
    2: 'Moderate',
    3: 'Severe',
    4: 'Proliferative DR'
}


def load_features_from_folders(images_path='gaussian_filtered_images/gaussian_filtered_images'):
    """
    Load images directly from organized folders and extract features
    
    Args:
        images_path (str): Path to the folder containing severity subfolders (0-4 or disease names)
    
    Returns:
        tuple: (X, y) where:
            - X (numpy.ndarray): Feature matrix of shape (num_images, num_features)
            - y (numpy.ndarray): Label vector of shape (num_images,)
    """
    
    X = []  # Features list
    y = []  # Labels list
    
    # Check if images folder exists
    if not os.path.exists(images_path):
        raise ValueError(f"Images folder '{images_path}' not found")
    
    print(f"Loading images from: {images_path}\n")
    
    # Iterate through severity folders
    for folder_name, class_label in FOLDER_TO_CLASS.items():
        folder_path = os.path.join(images_path, folder_name)
        
        # Check if folder exists
        if not os.path.exists(folder_path):
            print(f"WARNING: Folder '{folder_path}' not found. Skipping...")
            continue
        
        print(f"Processing severity class {class_label} ({folder_name})...")
        
        # Get all image files in the folder
        image_files = [f for f in os.listdir(folder_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  Found {len(image_files)} images")
        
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
                y.append(class_label)
                
                processed_count += 1
                
                # Print progress every 100 images
                if processed_count % 100 == 0:
                    print(f"    Processed {processed_count} images...")
            
            except Exception as e:
                print(f"    ERROR processing {image_file}: {e}")
        
        print(f"  Successfully processed: {processed_count} images\n")
    
    # Convert lists to numpy arrays
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    
    return X, y


def main():
    """
    Main execution: Load data, build model, train, and save
    """
    
    print("="*50)
    print("TRAINING DIABETIC RETINOPATHY CLASSIFIER")
    print("="*50)
    
    # Step 1: Load features from image folders
    print("\nStep 1: Loading images and extracting features...")
    X, y = load_features_from_folders('gaussian_filtered_images/gaussian_filtered_images')
    
    # Step 2: Prepare data (split and normalize)
    print("\nStep 2: Preparing data...")
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)
    
    # Step 3: Convert labels to one-hot encoding
    # Required for categorical crossentropy loss
    # Example: label 2 becomes [0, 0, 1, 0, 0]
    print("\nStep 3: Converting labels to one-hot encoding...")
    y_train_categorical = to_categorical(y_train, num_classes=5)
    y_test_categorical = to_categorical(y_test, num_classes=5)
    
    # Step 4: Build neural network
    print("\nStep 4: Building neural network...")
    model = build_mlp_model(input_features=X_train.shape[1], num_classes=5)
    
    # Print model architecture
    print("\nModel Architecture:")
    model.summary()
    
    # Step 5: Compile model
    print("\nStep 5: Compiling model...")
    model = compile_model(model)
    
    # Step 6: Train the model (3 epochs for quick demo)
    print("\nStep 6: Training model...")
    history = train_model(model, X_train, y_train_categorical, 
                         X_test, y_test_categorical, epochs=3, batch_size=32)
    
    # Step 7: Evaluate on test set
    print("\nStep 7: Evaluating model...")
    evaluate_model(model, X_test, y_test_categorical)
    
    # Step 8: Save the trained model
    print("\nStep 8: Saving model...")
    model.save('retinopathy_model.h5')
    print("Model saved as 'retinopathy_model.h5'")
    
    # Step 9: Save the feature scaler for later use in predictions
    print("\nStep 9: Saving feature scaler...")
    with open('feature_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Scaler saved as 'feature_scaler.pkl'")
    
    # Display class information
    print("\n" + "="*50)
    print("CLASS MAPPING")
    print("="*50)
    for class_label, name in CLASS_TO_NAME.items():
        print(f"  {class_label}: {name}")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE")
    print("="*50)


if __name__ == '__main__':
    main()
