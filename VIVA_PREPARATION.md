# Viva Preparation: Diabetic Retinopathy Classification

## Q1: Why Handcrafted Features Instead of Raw Pixels?

**Short Answer:**
Raw pixels are high-dimensional (128×128 = 16,384 values) and computationally expensive. Handcrafted features compress medical domain knowledge into 4 interpretable values: mean intensity, standard deviation, GLCM contrast, and GLCM energy. These explicitly capture texture patterns of blood vessel abnormalities that are medically relevant.

**Key Points to Remember:**

- Texture features are proven effective for vascular disease detection
- Features have clinical meaning (can explain predictions)
- Reduces overfitting on small dataset (3,664 images)
- Faster training and inference suitable for clinical deployment

---

## Q2: Why MLP Instead of CNN?

**Short Answer:**
MLPs are ideal for low-dimensional feature vectors (4 features). CNNs require large datasets (10,000+ images) and are designed for learning spatial patterns from raw pixels. Our handcrafted features already encode spatial relationships, so CNNs would be redundant. MLP is simpler, faster to train, and prevents overfitting.

**Key Points to Remember:**

- MLP: Simple, fast, interpretable
- CNN: Overkill for 4 features, requires more data
- Architecture: 4 → 64 → 32 → 5 (fully connected)
- No convolutional layers = no spatial convolution needed

---

## Q3: How Does the Model Train on Images (Not CSV)?

**Short Answer:**
The CSV only provides image IDs and labels. The pipeline works as follows:

1. **Organize:** Move images from original folders into `dataset/0-4/` using labels from CSV
2. **Extract Features:** For each image, apply preprocessing → extract 4 handcrafted features
3. **Load Dataset:** Create feature matrix **X** (3664 × 4) and label vector **y** (3664,)
4. **Train MLP:** MLP trains on **X** and **y** (not raw images), predicting severity labels

**The Flow:**

```
Image (128×128) → Preprocess → Extract Features (4 values) → MLP Training
                                                               ↓
                                                        Predicts Label (0-4)
```

**Key Points to Remember:**

- CSV is only used for organizing images initially
- Model trains on extracted features, not raw pixels
- Features are computed once before training (efficient)
- Inference: New image → Extract features → MLP prediction

---

## Q4: Academic Constraints Compliance

**Short Answer:**
The project complies with academic constraints in four ways:

1. **No Deep Learning Frameworks:** Uses only `os`, `csv`, `shutil`, `numpy`, `scikit-learn`, standard Keras

   - No custom neural network implementations
   - No PyTorch, TensorFlow models beyond basic Sequential

2. **No Pretrained Models:** Model trained from scratch on handcrafted features

   - No ImageNet weights, ResNet, VGG, or transfer learning
   - All weights randomly initialized and trained on our data

3. **Handcrafted Features Only:** No CNN or automatic feature learning

   - GLCM is traditional texture analysis (1973)
   - Features are manually designed, not learned

4. **Transparent & Reproducible:**
   - Each step explicitly coded and documented
   - No black-box preprocessing
   - Can be run on any machine with basic dependencies

**Key Points to Remember:**

- ✓ No pretrained models
- ✓ No CNN layers
- ✓ Explicit feature engineering
- ✓ Reproducible and auditable

---

## Common Viva Questions & Quick Answers

### Q: Why use GLCM specifically?

**A:** GLCM captures spatial relationships between pixels that mean/std alone cannot. It measures texture patterns (contrast and energy) which distinguish healthy vs. diseased retinas.

### Q: What if we used CNN instead?

**A:** CNNs would require 10,000+ images to train properly and wouldn't improve performance on this small dataset. Handcrafted features are interpretable and sufficient.

### Q: How does the model generalize to new images?

**A:** StandardScaler normalizes features using training data statistics. Any new image undergoes identical preprocessing and feature extraction, then fed to trained MLP.

### Q: Why 64-32-5 neurons?

**A:** Progressive dimensionality reduction: 4 → 64 (expand to learn interactions) → 32 (compress learned patterns) → 5 (output probabilities).

### Q: What if accuracy is low?

**A:**

- Feature engineering could be enhanced (add LBP, morphological features)
- Ensemble methods (Random Forest) could be tried
- More data collection would improve generalization
- But project focuses on demonstrating pipeline, not maximizing accuracy

### Q: How is this different from industry approaches?

**A:** Industry uses CNNs (better accuracy) and ensemble methods for robustness. Our approach prioritizes interpretability and educational value with resource efficiency.

### Q: Can this be deployed clinically?

**A:** Not directly—would need validation on larger dataset and regulatory approval. But demonstrates the complete ML pipeline suitable for clinical decision support systems.

---

## Memorizable One-Liners

1. **Features:** "Four texture features capture abnormalities better than 16K raw pixels"

2. **MLP:** "Shallow network on low-dimensional features prevents overfitting on small data"

3. **Training:** "CSV organizes images; MLP trains on extracted feature matrix, not pixels"

4. **Constraints:** "Handcrafted features + trained-from-scratch MLP + no CNNs = academic compliance"

---

## Flow Diagram (for whiteboarding)

```
Image → Grayscale → Histogram Eq. → Feature Extraction (4 values)
                                          ↓
                                    StandardScaler
                                          ↓
                                    MLP (4→64→32→5)
                                          ↓
                                  Severity Label (0-4)
```

---

## Technical Terms to Know

| Term                 | Definition                                                         |
| -------------------- | ------------------------------------------------------------------ |
| **GLCM**             | Gray Level Co-occurrence Matrix; captures pixel pair relationships |
| **Contrast**         | Measure of local intensity variation in texture                    |
| **Energy**           | Measure of texture uniformity (higher = more ordered)              |
| **Stratified Split** | Train-test split that preserves class distribution                 |
| **StandardScaler**   | Normalizes features (mean=0, std=1)                                |
| **MLP**              | Multi-Layer Perceptron; fully connected neural network             |
| **ReLU**             | Rectified Linear Unit; activation function allowing non-linearity  |
| **Softmax**          | Output activation; converts to probability distribution            |

---

## What NOT to Say in Viva

❌ "We use CNN for better accuracy"  
✓ "We use handcrafted features for interpretability"

❌ "We transfer learning from ImageNet"  
✓ "We train from scratch on our features"

❌ "Raw pixels directly to neural network"  
✓ "Feature extraction pipeline before MLP"

❌ "CSV file trains the model"  
✓ "CSV organizes data; features train the model"

---

## Practice Answers Format

**For each question, answer in this structure:**

1. **Direct answer** (1 sentence)
2. **Why this choice** (2-3 sentences)
3. **Technical detail** (if asked for more depth)

**Example:**

- Q: "Why MLP?"
- A: "Because we have only 4 features, and MLP is efficient for low-dimensional data. [Why:] CNNs are designed for learning spatial patterns from raw images, but our handcrafted features already encode that information. [Detail:] Our MLP has 64-32-5 architecture for progressive dimensionality reduction."

---

**Pro Tip:** Practice explaining this project in 2 minutes, 5 minutes, and 10 minutes. Vivas often ask you to summarize first, then dive deeper.
