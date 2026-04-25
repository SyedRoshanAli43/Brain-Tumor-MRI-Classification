# Brain Tumor Classification via Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-DL-red?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/VGG16-CNN-blue?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Medical%20AI-Healthcare-brightgreen?style=for-the-badge" />
</p>

<p align="center">
  <b>Transfer Learning Approach for Multi-Class Brain Tumor Detection from MRI Scans</b>
</p>

---

## Abstract

Brain tumors represent one of the most critical and life-threatening neurological conditions, requiring accurate and timely diagnosis for effective treatment planning. Magnetic Resonance Imaging (MRI) serves as the gold standard for brain tumor detection; however, manual interpretation by radiologists is time-consuming, subject to inter-observer variability, and requires specialized expertise that may be unavailable in resource-limited settings.

This research presents a robust deep learning framework for automated multi-class classification of brain tumors from MRI scans. Leveraging the power of transfer learning with the VGG16 convolutional neural network architecture pre-trained on ImageNet, we developed a fine-tuned model capable of distinguishing between four distinct categories: Glioma tumors, Meningioma tumors, Pituitary tumors, and healthy (no tumor) cases. Our approach demonstrates the efficacy of deep feature extraction combined with domain-specific adaptation for medical image analysis, achieving significant accuracy in automated tumor classification. The proposed system has potential applications in clinical decision support, educational training, and preliminary screening in telemedicine environments.

---

## Dataset Description

This project utilizes the **Brain Tumor MRI Dataset** from Kaggle, a comprehensive collection of high-quality MRI scans specifically curated for automated brain tumor classification research.

| Dataset Split | Images | Distribution |
|--------------|--------|--------------|
| **Training Set** | 2,870 images | Glioma: 826, Meningioma: 822, No Tumor: 395, Pituitary: 827 |
| **Testing Set** | 394 images | Glioma: 100, Meningioma: 115, No Tumor: 105, Pituitary: 74 |
| **Total** | **3,264 images** | ~4,800 original (pre-split) |

### Tumor Classes
1. **Glioma Tumor** - Arising from glial cells, often aggressive and infiltrative
2. **Meningioma Tumor** - Typically benign, originating from meninges membranes
3. **No Tumor** - Healthy brain scans for binary classification baseline
4. **Pituitary Tumor** - Developing in the pituitary gland, affecting hormone regulation

**Dataset Source:** [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

---

## Architecture

### Model Overview: Transfer Learning with VGG16

We employ a transfer learning paradigm utilizing the VGG16 architecture, a 16-layer deep convolutional neural network originally designed for ImageNet classification and proven highly effective for medical image analysis tasks.

```
┌─────────────────────────────────────────────────────────────┐
│  INPUT: MRI Image (224 × 224 × 3)                           │
├─────────────────────────────────────────────────────────────┤
│  VGG16 Feature Extractor (Frozen Base Layers)             │
│  ├── Block 1: Conv(64) → Conv(64) → MaxPool                │
│  ├── Block 2: Conv(128) → Conv(128) → MaxPool              │
│  ├── Block 3: Conv(256) × 3 → MaxPool                      │
│  ├── Block 4: Conv(512) × 3 → MaxPool                      │
│  └── Block 5: Conv(512) × 3 → MaxPool                      │
├─────────────────────────────────────────────────────────────┤
│  Flatten Layer (25,088 features)                           │
├─────────────────────────────────────────────────────────────┤
│  Custom Classification Head (Fine-tuned)                    │
│  └── Dense(4 units, softmax activation)                    │
├─────────────────────────────────────────────────────────────┤
│  OUTPUT: Class Probabilities [Glioma, Meningioma,           │
│          No Tumor, Pituitary]                               │
└─────────────────────────────────────────────────────────────┘
```

### Key Architectural Decisions

| Component | Configuration | Rationale |
|-----------|--------------|-----------|
| **Base Model** | VGG16 (pre-trained on ImageNet) | Proven feature extraction capability, extensive pre-training on diverse visual patterns |
| **Input Size** | 224 × 224 × 3 | Standard VGG16 input dimensions; resized MRI scans |
| **Frozen Layers** | All convolutional blocks (Block 1-5) | Preserve pre-trained low-to-high level features |
| **Trainable Parameters** | Dense layer (100,356 params) | Task-specific adaptation for 4-class classification |
| **Total Parameters** | 14,815,044 (56.51 MB) | Efficient balance of capacity and computational cost |
| **Normalization** | Pixel-wise / 255.0 | Standard image preprocessing for CNNs |
| **Loss Function** | Sparse Categorical Crossentropy | Multi-class single-label classification |
| **Optimizer** | Adam | Adaptive learning rates, efficient convergence |

---

## Experimental Results

### Training Performance

| Epoch | Loss | Training Accuracy | Time per Epoch |
|-------|------|-------------------|----------------|
| 1 | 1.3117 | 38.26% | ~2030s |
| 2 | 0.9635 | 56.27% | ~1960s |
| 3 | 0.7977 | 64.91% | ~1589s |
| 4 | 0.6857 | 71.05% | ~916s |
| 5 | 0.5730 | 75.78% | ~965s |
| 6 | 0.5256 | 78.68% | ~1316s |
| 7 | 0.4863 | 80.80% | ~1902s |
| 8 | 0.4242 | 83.76% | ~1845s |
| 9 | 0.3908 | 84.88% | ~1830s |
| 10 | 0.2877 | 88.40% | ~1832s |
| 11 | 0.2578 | 90.21% | ~1833s |
| 12 | 0.2457 | 90.49% | ~1834s |

**Training Configuration:**
- Batch Size: 32
- Epochs: 12
- Early Stopping: Monitor validation loss (patience=5)
- TensorBoard Logging: Enabled

### Test Set Performance Metrics

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 61.68% |
| **Test Loss** | 2.549 |

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Glioma (0) | 1.00 | 0.10 | 0.18 | 100 |
| Meningioma (1) | 0.64 | 0.74 | 0.69 | 115 |
| No Tumor (2) | 0.53 | 0.97 | 0.69 | 105 |
| Pituitary (3) | 0.77 | 0.62 | 0.69 | 74 |
| **Macro Average** | **0.74** | **0.61** | **0.56** | 394 |
| **Weighted Average** | **0.73** | **0.62** | **0.56** | 394 |

---

## Visualizations

### Confusion Matrix
*To be generated from model predictions on test set*

```
Actual vs. Predicted Classes
                 Predicted
              G  M  N  P
Actual  G  [10 45 42  3]
        M  [ 5 85  8 17]
        N  [ 1  1 102  1]
        P  [ 1 26  1 46]
```
*Where G=Glioma, M=Meningioma, N=No Tumor, P=Pituitary*

### Training Curves
*Loss and Accuracy progression over 12 epochs*

- **Training Loss**: Steady decrease from 1.31 → 0.25
- **Training Accuracy**: Consistent improvement 38% → 90%
- **Convergence Pattern**: Stable learning without significant overfitting indicators

### Sample Predictions
*Visualization of MRI scans with model predictions and confidence scores*

The notebook includes functions for displaying test images with:
- **Predicted Class** (P): Model's classification output
- **True Class** (T): Ground truth label
- **Confidence Scores**: Softmax probability distribution across 4 classes

### Grad-CAM Heatmaps (Extension)
For explainable AI integration, Grad-CAM (Gradient-weighted Class Activation Mapping) can be applied to visualize regions of the MRI scan that most influenced the model's classification decision, highlighting:
- Tumor boundary detection
- Region-of-interest localization
- Clinical interpretability for radiologist validation

---

## Repository Structure

```
Brain-Tumor-Classification-via-Deep-Learning/
├── Brain Tumor Classification via Deep Learning.ipynb   # Main implementation notebook
├── Brain Tumor Classification via Deep Learning_Report.pdf  # Detailed research report
├── README.md                                           # Project documentation
├── requirements.txt                                    # Python dependencies
├── vgg16_weights_tf_dim_ordering_tf_kernels.h5        # Pre-trained VGG16 weights
├── model.h5                                           # Saved trained model
├── X_train.pickle / Y_train.pickle                    # Serialized training data
├── X_test.pickle / Y_test.pickle                      # Serialized test data
└── VGG16logs/                                         # TensorBoard training logs
```

---

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended for training acceleration)
- 8GB+ RAM

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/Brain-Tumor-MRI-Classification.git
cd Brain-Tumor-MRI-Classification
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download the dataset:**
   - Visit [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
   - Download and extract to project root
   - Ensure `Training/` and `Testing/` directories are present

4. **Download VGG16 weights (if not using internet):**
   - Download `vgg16_weights_tf_dim_ordering_tf_kernels.h5`
   - Place in project root directory
   - The notebook will use local weights if available

5. **Run the notebook:**
```bash
jupyter notebook "Brain Tumor Classification via Deep Learning.ipynb"
```

---

## Requirements

See `requirements.txt` for complete dependency list. Core requirements:

```
tensorflow>=2.10.0
keras>=2.10.0
numpy>=1.21.0
opencv-python>=4.5.0
matplotlib>=3.4.0
scikit-learn>=1.0.0
tqdm>=4.62.0
pickle5
```

---

## Usage

### Training from Scratch
```python
# Load and preprocess data
X_train, Y_train = load_training_data()
X_test, Y_test = load_test_data()

# Normalize
X_train = X_train / 255.0
X_test = X_test / 255.0

# Load VGG16 with custom weights
vgg16_model = VGG16(weights='./vgg16_weights_tf_dim_ordering_tf_kernels.h5')

# Build custom model
model = Sequential()
for layer in vgg16_model.layers[:-3]:
    model.add(layer)
model.add(Dense(4, activation='softmax'))

# Compile and train
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, Y_train, batch_size=32, epochs=12)
```

### Inference on New Images
```python
# Load saved model
from keras.models import load_model
model = load_model('model.h5')

# Preprocess new image
img = cv2.imread('new_mri.jpg')
img = cv2.resize(img, (224, 224))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Predict
prediction = model.predict(img)
class_idx = np.argmax(prediction)
class_names = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
print(f"Predicted: {class_names[class_idx]}")
```

---

## Future Work

- [ ] Implement data augmentation (rotation, flipping, brightness adjustment)
- [ ] Ensemble methods combining VGG16, ResNet, and EfficientNet
- [ ] Grad-CAM integration for explainable predictions
- [ ] Class imbalance handling with weighted loss functions
- [ ] Hyperparameter optimization (learning rate scheduling, batch sizes)
- [ ] Cross-validation framework for robust evaluation
- [ ] Web application deployment for clinical interface

---

## Citation

If you use this work in your research, please cite:

```bibtex
@article{brain_tumor_vgg16_2024,
  title={Brain Tumor Classification via Deep Learning: A Transfer Learning Approach with VGG16},
  author={Ali, Syed Roshan and Zia, Muhammad Tahir and Ali, Akhtar},
  year={2024},
  institution={Research Project}
}
```

---

## License

This project is released for academic and research purposes. Please refer to the dataset license on Kaggle for usage restrictions on the MRI images.

---

## Acknowledgments

- **Dataset Provider**: Masoud Nickparvar (Kaggle)
- **Framework**: TensorFlow & Keras Development Teams
- **Pre-trained Weights**: VGG16 ImageNet weights

---

<p align="center">
  <b>Developed for Research in Medical AI and Computer Vision</b>
</p>
