"""
Script to organize diabetic retinopathy images into class-wise folders (0-4)
based on severity labels from train.csv

Severity mapping:
0 = No DR (No Diabetic Retinopathy)
1 = Mild
2 = Moderate
3 = Severe
4 = Proliferate DR (Proliferative Diabetic Retinopathy)
"""

import os
import csv
import shutil
from pathlib import Path

# Configuration
CSV_FILE = 'train.csv'
IMAGES_SOURCE_DIR = 'gaussian_filtered_images/gaussian_filtered_images'
DATASET_OUTPUT_DIR = 'dataset'

# Create output directories for each severity level
def create_output_folders():
    """Create dataset/0 through dataset/4 folders"""
    for severity_level in range(5):
        folder_path = os.path.join(DATASET_OUTPUT_DIR, str(severity_level))
        os.makedirs(folder_path, exist_ok=True)
        print(f"Created folder: {folder_path}")

# Read CSV and move images to appropriate folders
def organize_images():
    """
    Read train.csv and move images from source to dataset/[severity_level]
    """
    moved_count = 0
    failed_count = 0
    
    with open(CSV_FILE, 'r') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row in reader:
            image_id = row['id_code']
            severity = row['diagnosis']
            
            # Try to find the image in the source directory
            image_path = None
            for filename in os.listdir(IMAGES_SOURCE_DIR):
                if filename.startswith(image_id):
                    image_path = os.path.join(IMAGES_SOURCE_DIR, filename)
                    break
            
            if image_path is None:
                print(f"WARNING: Image not found for id {image_id}")
                failed_count += 1
                continue
            
            # Create destination path
            destination_folder = os.path.join(DATASET_OUTPUT_DIR, severity)
            destination_path = os.path.join(destination_folder, os.path.basename(image_path))
            
            try:
                # Move the image file
                shutil.move(image_path, destination_path)
                moved_count += 1
                
                # Print progress every 500 images
                if moved_count % 500 == 0:
                    print(f"Moved {moved_count} images...")
                    
            except Exception as e:
                print(f"ERROR moving {image_id}: {e}")
                failed_count += 1
    
    # Print summary
    print("\n" + "="*50)
    print("ORGANIZATION COMPLETE")
    print("="*50)
    print(f"Successfully moved: {moved_count} images")
    print(f"Failed to move: {failed_count} images")
    print(f"Dataset structure: {DATASET_OUTPUT_DIR}/[0-4]/")

def main():
    """Main execution function"""
    print("Starting diabetic retinopathy dataset organization...")
    print("="*50)
    
    # Check if CSV file exists
    if not os.path.exists(CSV_FILE):
        print(f"ERROR: {CSV_FILE} not found in current directory")
        return
    
    # Check if source directory exists
    if not os.path.exists(IMAGES_SOURCE_DIR):
        print(f"ERROR: Source directory {IMAGES_SOURCE_DIR} not found")
        return
    
    # Create output folders
    create_output_folders()
    print()
    
    # Organize images
    organize_images()

if __name__ == '__main__':
    main()
