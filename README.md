# Handwritten Digit Recognition

A handwritten digit recognition system built using **Python, TensorFlow, and Convolutional Neural Networks (CNNs)**. The model is trained on the MNIST dataset to classify handwritten digits (0–9) and can make predictions on custom input images.

## Overview

This project uses deep learning and computer vision to recognize handwritten digits from images.

A CNN is trained on the MNIST dataset, which contains 70,000 grayscale images of handwritten digits. Custom images are then processed using OpenCV and passed to the trained model for classification.

## Model Architecture

The model uses a Convolutional Neural Network with the following layers:

| Layer | Configuration |
|---|---|
| Input | 28 × 28 grayscale image |
| Convolution | 32 filters, 3 × 3 kernel, ReLU |
| Max Pooling | 2 × 2 |
| Convolution | 64 filters, 3 × 3 kernel, ReLU |
| Max Pooling | 2 × 2 |
| Flatten | Converts feature maps into a vector |
| Dense | 128 neurons, ReLU |
| Dropout | 25% |
| Output | 10 neurons, Softmax |

The convolutional layers extract visual features, while the dense layers use these features to classify the digit.

## Image Preprocessing

Custom input images are processed using OpenCV before being passed to the model:

1. Convert the image to grayscale.
2. Apply Gaussian blur and Otsu thresholding to reduce noise.
3. Detect and correct image polarity.
4. Extract the digit using contour-based bounding boxes.
5. Resize the digit while preserving its aspect ratio.
6. Center it on a 28 × 28 canvas.
7. Normalize pixel values to the range [0, 1].

This preprocessing helps make custom images more compatible with the MNIST training data.

## Tech Stack

- **Python** – Core programming language
- **TensorFlow / Keras** – Neural network construction and training
- **OpenCV** – Image processing and preprocessing
- **NumPy** – Numerical operations
- **Matplotlib** – Image visualization

## Project Structure

```text
Handwritten-digit-classifier/
│
├── main.py              # Model training and digit prediction
├── handwritten.keras    # Trained CNN model
├── numbers/             # Custom handwritten digit images
│   ├── num1.png
│   ├── num2.png
│   └── ...
│
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/prabhu0x/Handwritten-digit-classifier.git
cd Handwritten-digit-classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Linux / macOS**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install tensorflow opencv-python numpy matplotlib
```

### 4. Run the project

```bash
python main.py
```

The program loads the trained model, processes the images inside the `numbers/` directory, and displays the predicted digit along with its confidence score.

## Making Predictions on Custom Images

Place your handwritten digit images inside the `numbers/` directory using the naming convention:

```text
num1.png
num2.png
num3.png
...
```

The program processes each image and outputs:

- Predicted digit
- Prediction confidence
- Runner-up prediction and its confidence
- Visual representation of the processed image

## Dataset

The model is trained using the [MNIST Handwritten Digit Dataset](https://www.tensorflow.org/datasets/catalog/mnist), a widely used benchmark dataset in machine learning containing 28 × 28 grayscale images of handwritten digits from 0 to 9.

---

*Built as a hands-on exploration of deep learning, convolutional neural networks, and computer vision.*
