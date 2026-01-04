# Diabetic Retinopathy Severity Classification using Handcrafted Features

## Problem Statement

Diabetic Retinopathy (DR) is a microvascular complication of diabetes that damages blood vessels in the retina, potentially leading to vision loss if left untreated. Early detection and severity classification are crucial for preventing progression and enabling timely clinical intervention. This project develops an automated classification system to predict the severity level of diabetic retinopathy from fundus (retinal) images using traditional machine learning approaches.

## Dataset Description

### Source

Retinal fundus images from diabetic retinopathy screening datasets (Gaussian-filtered preprocessed versions).

### Image Characteristics

- **Format:** PNG images (128×128 pixels after preprocessing)
- **Preprocessing Applied:** Gaussian filtering (noise reduction)
- **Total Images:** 3,664 labeled samples
- **Image Type:** Grayscale fundus photographs of the retina

### Class Distribution (Severity Levels)

- **0 - No DR:** No diabetic retinopathy detected (healthy retina)
- **1 - Mild:** Microaneurysms and/or retinal hemorrhages
- **2 - Moderate:** More prominent blood vessel abnormalities
- **3 - Severe:** Advanced vascular damage, cotton-wool spots, venous beading
- **4 - Proliferative DR:** Neovascularization (abnormal new blood vessel growth)

## Methodology

### 1. Data Organization

**File:** `organize_dataset.py`

The images are reorganized from categorical folders (No_DR, Mild, Moderate, etc.) into numeric severity folders (0-4) based on labels provided in `train.csv`:

```
dataset/
├── 0/  (No DR images)
├── 1/  (Mild images)
├── 2/  (Moderate images)
├── 3/  (Severe images)
└── 4/  (Proliferative images)
```

### 2. Preprocessing Steps

**File:** `features.py`

Each image undergoes the following preprocessing:

1. **Grayscale Conversion:** Convert RGB/color image to grayscale (128×128)

   - Reduces computational complexity
   - Focuses on intensity patterns relevant to DR detection

2. **Histogram Equalization:** Enhance contrast using CLAHE equivalent

   - Improves visibility of subtle vascular structures
   - Normalizes lighting variations across images
   - Formula: Maps pixel intensities to improve dynamic range utilization

3. **Normalization:** Pixel values normalized to [0, 255] range
   - Ensures consistent feature scale across dataset

### 3. Handcrafted Feature Extraction

**File:** `features.py`

Rather than relying on automatically learned features from neural networks, we manually engineer 4 texture and intensity features:

#### Feature Set:

1. **Mean Intensity** - Average brightness of the retinal image

   - Captures overall illumination and pathology extent
   - Formula: $\mu = \frac{1}{N} \sum_{i=1}^{N} I(i)$

2. **Standard Deviation of Intensity** - Measure of intensity variation/contrast

   - Higher values indicate more texture variation and abnormalities
   - Formula: $\sigma = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (I(i) - \mu)^2}$

3. **GLCM Contrast** - Gray Level Co-occurrence Matrix texture feature

   - Measures local variation in pixel intensities
   - Captures fine texture patterns of blood vessel abnormalities
   - High contrast indicates pronounced vascular changes
   - Formula: $\text{Contrast} = \sum_{i,j} (i-j)^2 P(i,j)$

4. **GLCM Energy** - Measure of texture uniformity/orderliness
   - Indicates whether pixels form ordered patterns
   - Healthy retinas typically show more uniform/ordered textures
   - Formula: $\text{Energy} = \sum_{i,j} P(i,j)^2$

**GLCM (Gray Level Co-occurrence Matrix):**

- Computed over 4 directions (0°, 45°, 90°, 135°) at pixel distance 1
- Captures spatial relationships between pixels that raw values miss
- Particularly effective for texture-based disease detection

### 4. Dataset Loading

**File:** `dataset_loader.py`

- Loads all 3,664 images from organized folders
- Extracts features for each image using the pipeline above
- Stores features in matrix **X** (3664 × 4)
- Stores corresponding labels in vector **y** (3664,)
- Generates summary statistics of class distribution

### 5. Model Architecture - Hybrid Approach

**File:** `train_model.py`

#### Why "Hybrid"?

- **Feature Fusion:** Combines multiple complementary features (intensity + texture)
- **Shallow Neural Network:** Uses MLP on fused features rather than deep learning on raw pixels

#### Multi-Layer Perceptron (MLP) Architecture:

```
Input Layer (4 features)
    ↓
Dense Layer 1: 64 neurons, ReLU activation
    ↓ [Non-linearity allows learning complex feature interactions]
Dense Layer 2: 32 neurons, ReLU activation
    ↓ [Progressive dimensionality reduction]
Output Layer: 5 neurons, Softmax activation
    ↓ [Probability distribution over 5 severity classes]
```

#### Training Configuration:

- **Loss Function:** Categorical Cross-Entropy

  - Appropriate for multi-class classification
  - Formula: $L = -\sum_{i=1}^{5} y_i \log(\hat{y}_i)$

- **Optimizer:** Adam (Adaptive Moment Estimation)

  - Combines momentum and RMSprop for efficient convergence
  - Learning rate: 0.001

- **Metrics:** Accuracy (% of correct predictions)

- **Data Split:** 80% training, 20% testing
- **Stratified Split:** Maintains class distribution in both sets
- **Normalization:** StandardScaler (zero mean, unit variance)
- **Epochs:** 20 training iterations
- **Batch Size:** 32 samples per update

### 6. Model Inference

**File:** `predict.py`

- Loads trained model (`retinopathy_model.h5`)
- Accepts a retinal image path
- Extracts features using the same preprocessing pipeline
- Predicts severity level with confidence score
- Outputs human-readable severity classification

## Why Avoid CNNs and Pretrained Models?

### 1. **Educational Value**

- This project demonstrates traditional machine learning fundamentals
- Students learn explicit feature engineering and model training
- Clear understanding of each pipeline component (no black boxes)

### 2. **Computational Efficiency**

- Handcrafted features are computed once and reused
- Training MLP on 4 features is extremely fast (minutes vs. hours)
- Suitable for resource-constrained environments

### 3. **Interpretability**

- Each of the 4 features has clear medical/clinical meaning
- Model predictions can be explained by feature values
- CNNs learn abstract representations that are difficult to interpret

### 4. **Dataset Constraints**

- 3,664 images is relatively small for training deep CNNs from scratch
- Pretrained models introduce unnecessary complexity for this task
- Handcrafted features work surprisingly well for texture-based disease detection

### 5. **Avoiding Overfitting**

- Shallow MLP on carefully engineered features generalizes better
- Reduces overfitting risk common with large neural networks on small datasets
- No need for data augmentation or regularization tricks

## Project File Structure

```
archive (1)/
├── train.csv                          # Labels and image IDs
├── gaussian_filtered_images/
│   └── gaussian_filtered_images/      # Original organized images
│       ├── No_DR/
│       ├── Mild/
│       ├── Moderate/
│       ├── Severe/
│       └── Proliferate_DR/
├── organize_dataset.py                # Data reorganization script
├── features.py                        # Feature extraction pipeline
├── dataset_loader.py                  # Dataset loading and caching
├── train_model.py                     # Model training script
├── predict.py                         # Inference/prediction script
├── retinopathy_model.h5              # Trained model (generated)
├── feature_scaler.pkl                # Feature normalization (generated)
└── README.md                          # This file
```

## Usage Instructions

### Prerequisites

```bash
pip install numpy scikit-learn opencv-python scikit-image tensorflow
```

### Step 1: Organize Dataset

```bash
python organize_dataset.py
```

Reorganizes images into `dataset/0/`, `dataset/1/`, etc.

### Step 2: Train Model

```bash
python train_model.py
```

- Loads images from organized folders
- Extracts features
- Trains MLP model
- Saves as `retinopathy_model.h5`

### Step 3: Make Predictions

```bash
python predict.py path/to/retinal_image.png
```

Outputs predicted severity with confidence score and probability distribution.

## Output Format

### Classification Output

- **Severity Levels (0-4):**
  - 0: No DR
  - 1: Mild
  - 2: Moderate
  - 3: Severe
  - 4: Proliferative DR

### Prediction Display

```
============================================================
DIABETIC RETINOPATHY SEVERITY PREDICTION
============================================================

Image: path/to/image.png

Predicted Severity: MODERATE
Confidence: 87.34%

Probability Distribution:
No DR          | ▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░ |  0.02%
Mild           | ▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░ |  8.12%
Moderate       | ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░ | 87.34%
Severe         | ▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░ |  3.45%
Proliferative  | ▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░ |  1.07%
```

## Technical Justification

### Feature Engineering Effectiveness

- **GLCM features** have been extensively validated in medical image analysis
- Texture features are particularly effective for vascular disease detection
- Four carefully selected features outperform random CNN initialization on small datasets

### Model Selection Rationale

- **MLP** is ideal for low-dimensional feature vectors
- Prevents overfitting compared to deeper architectures
- Fast training and inference suitable for clinical deployment

### Evaluation Methodology

- Stratified train-test split ensures representative evaluation
- StandardScaler normalization prevents feature dominance by magnitude
- Accuracy metric combined with per-class probability output

## Limitations and Future Work

### Current Limitations

- Fixed 128×128 image size may lose fine details
- Only 4 handcrafted features capture limited information
- MLP lacks spatial relationship modeling

### Future Enhancements

- Include additional texture features (LBP, Haralick features)
- Implement ensemble methods (Random Forest, SVM)
- Add morphological features (vessel count, diameter measurements)
- Incorporate domain expert knowledge for feature selection
- Expand to larger dataset for robustness evaluation

## References

- **GLCM Texture Analysis:** Haralick, R. M. (1973). "Statistical and structural approaches to texture." IEEE Transactions on Computers.
- **Diabetic Retinopathy Classification:** Kaggle EyePACS dataset documentation
- **Texture Features in Medical Imaging:** Nixon, M. S., & Aguado, A. S. (2012). Feature extraction & image processing for computer vision.

## Author Notes

This project prioritizes **clarity, reproducibility, and educational value** over state-of-the-art performance. Each component is self-contained, well-documented, and suitable for academic demonstration.

---

**Project Type:** College/University Machine Learning Assignment  
**Difficulty Level:** Beginner to Intermediate  
**Estimated Completion Time:** 30-45 minutes (full pipeline execution)
