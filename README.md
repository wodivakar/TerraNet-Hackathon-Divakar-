# 🌿 TerraSeg: Rugged Terrain Segmentation

A deep learning solution for binary semantic segmentation of off-road terrain images.

## 🏆 Competition

**TerraSeg: Rugged Terrain Segmentation** - Kaggle Competition  
Sponsored by TensorFlow Prayagraj

**Objective:** Classify each pixel in an RGB image as either terrain of interest (foreground) or background.

## 📊 Dataset

| Split | Images | Description |
|-------|--------|-------------|
| Train | 3,174 | RGB images + grayscale masks |
| Test | 1,002 | RGB images (padded) |

- **Image Size:** 540 × 960 pixels
- **Mask Encoding:** Grayscale values {27, 39} → Foreground, else → Background

## 🧠 Solution Architecture

### Model: U-Net with ResNet34 Encoder

```
Input (256×256×3)
    │
    ▼
┌─────────────────┐
│  ResNet34       │  ← Pre-trained on ImageNet
│  (Encoder)      │
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  U-Net Decoder  │  ← Skip connections
│  with UpBlocks  │
└─────────────────┘
    │
    ▼
Output (256×256×1)
```

### Key Components

| Component | Choice |
|-----------|--------|
| **Encoder** | ResNet34 (pre-trained) |
| **Loss** | Dice + BCE Loss |
| **Optimizer** | Adam (lr=1e-4) |
| **Scheduler** | ReduceLROnPlateau |
| **Augmentation** | Horizontal Flip |
| **Threshold** | Optimized on validation set |

## 🚀 Quick Start

### Run on Kaggle

1. Go to the [competition page](https://www.kaggle.com/competitions/terra-seg-rugged-terrain-segmentation)
2. Create a new notebook
3. Upload `terra_seg_solution_v4.ipynb`
4. Enable **GPU** (Settings → Accelerator → GPU P100)
5. Run all cells
6. Submit `submission.csv`

### Local Setup

```bash
# Clone the repository
git clone https://github.com/wodivakar/TerraNet-Hackathon-Divakar-.git
cd TerraNet-Hackathon-Divakar-

# Install dependencies
pip install torch torchvision opencv-python pandas numpy tqdm scikit-learn
```

## 📁 Repository Structure

```
├── terra_seg_solution_v4.ipynb  # Main solution notebook
├── best_model.pth               # Trained model weights
├── submission.csv               # Competition submission file
└── README.md                    # This file
```

## 📈 Results

| Metric | Validation | Test (Leaderboard) |
|--------|------------|-------------------|
| **IoU** | ~0.86 | 0.734 |

## 🔧 Configuration

```python
class CFG:
    IMG_SIZE = 256          # Training image size
    ORIGINAL_SIZE = (540, 960)  # Submission size
    BATCH_SIZE = 16
    EPOCHS = 30
    LEARNING_RATE = 1e-4
    VAL_SPLIT = 0.1
    FG_VALUES = {27, 39}    # Foreground pixel values
```

## 📝 Evaluation Metric

**Mean Intersection over Union (IoU)**

```
IoU = |Prediction ∩ Ground Truth| / |Prediction ∪ Ground Truth|
```

Submissions are RLE-encoded and compared against hidden ground truth masks.

## 🛠️ Technical Details

### Data Pipeline
1. Load RGB image and grayscale mask
2. Resize to 256×256
3. Normalize with ImageNet mean/std
4. Convert mask: {27, 39} → 1, else → 0

### Training
1. Train/Val split: 90%/10%
2. Dice + BCE loss for class imbalance
3. ReduceLROnPlateau for adaptive learning rate
4. Save best model based on validation IoU

### Inference
1. Load best model weights
2. Predict on test images
3. Resize predictions to 540×960
4. Apply optimal threshold
5. RLE encode for submission

## 👤 Author

**Divakar Bhatt**

## 📄 License

This project is for educational purposes as part of the TerraSeg Kaggle Competition.

---

*Built with PyTorch 🔥*
