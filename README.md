# Traffic Sign Classifier

A deep learning project for classifying traffic signs using PyTorch. This project implements a Convolutional Neural Network (CNN) to recognize 43 different types of German traffic signs from the GTSRB (German Traffic Sign Recognition Benchmark) dataset.

## Features

- 🚦 Classifies 43 different traffic sign categories
- 🧠 Custom CNN architecture optimized for traffic sign recognition
- 📊 Training with validation and model checkpointing
- 🔮 Easy-to-use prediction script for single image classification
- 🎨 Data augmentation for improved model generalization

## Requirements

- Python 3.7+
- PyTorch
- torchvision
- PIL (Pillow)
- matplotlib
- numpy

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd traffic-sign-classifier
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install torch torchvision pillow matplotlib numpy
```

## Usage

### Training the Model

Train the model on the GTSRB dataset:

```bash
python train.py
```

The training script will:
- Automatically download the GTSRB dataset (if not already present)
- Train the model for 5 epochs with a batch size of 32
- Save the best model based on validation accuracy to `traffic_signs_model.pth`
- Display training loss and validation accuracy after each epoch

**Training Parameters:**
- Epochs: 5
- Batch Size: 32
- Learning Rate: 0.001
- Optimizer: Adam
- Loss Function: CrossEntropyLoss

### Making Predictions

To classify a traffic sign image:

1. Place your image in the project root directory (or update the path in `predict.py`)
2. Run the prediction script:

```bash
python predict.py
```

The script will:
- Load the trained model
- Preprocess the image
- Display the image with the predicted class label
- Print the predicted class ID and name

**Note:** By default, the script looks for `image.png` in the project root. You can modify the `img_path` variable in `predict.py` to use a different image.

## Model Architecture

The `TrafficSignNet` model consists of:

- **3 Convolutional Layers:**
  - Conv1: 3 → 32 channels (3x3 kernel, padding=1)
  - Conv2: 32 → 64 channels (3x3 kernel, padding=1)
  - Conv3: 64 → 128 channels (3x3 kernel, padding=1)
  
- **Max Pooling:** Applied after each convolutional layer (2x2, stride=2)

- **Fully Connected Layers:**
  - FC1: 128×8×8 → 128 (with ReLU activation)
  - Dropout: 0.5
  - FC2: 128 → 43 (output layer for 43 classes)

## Dataset

This project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset, which contains:
- 43 different traffic sign classes
- Training and test splits
- Images of various sizes and conditions

The dataset is automatically downloaded when you run `train.py` for the first time.

## Traffic Sign Classes

The model can classify 43 different traffic signs, including:
- Speed limits (20, 30, 50, 60, 70, 80, 100, 120 km/h)
- Prohibitions (No passing, No entry, No vehicles, etc.)
- Warnings (Dangerous curves, Construction, Pedestrians, etc.)
- Mandatory signs (Turn right/left, Ahead only, Roundabout, etc.)

See `predict.py` for the complete list of class names.

## Data Augmentation

During training, the following augmentations are applied:
- Random rotation (±10 degrees)
- Color jitter (brightness and contrast variations)
- Image resizing to 64×64 pixels
- Normalization

## Model Performance

The model saves checkpoints based on validation accuracy. The best model is automatically saved to `traffic_signs_model.pth` during training.

