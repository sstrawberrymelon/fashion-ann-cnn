# Fashion-MNIST Image Classification: ANN vs CNN

## 1. Project Overview

This project explores image classification using Artificial Neural Networks (ANN) and Convolutional Neural Networks (CNN).

The objective is to build, train, and compare two deep learning architectures using the Fashion-MNIST dataset.

The experiment investigates how different neural network architectures perform when classifying grayscale clothing images into 10 categories.

## 2. Research Question

How does a Convolutional Neural Network compare with a fully connected Artificial Neural Network in Fashion-MNIST image classification?

## 3. Dataset

**Fashion-MNIST** is a dataset containing 70,000 grayscale images of clothing items.

- Training images: 60,000
- Test images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10

The original training dataset was divided into:
- Training: 54,000 images
- Validation: 6,000 images
- Testing: 10,000 images

The ten categories are T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot.

## 4. Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- NVIDIA Tesla T4 GPU

## 5. Model Architectures

### Artificial Neural Network (ANN)

The ANN uses fully connected layers to classify flattened image inputs.

Architecture:
- Input: 784 features
- Hidden layer 1: 128 neurons
- Hidden layer 2: 64 neurons
- Output: 10 classes
- Activation function: ReLU

### Convolutional Neural Network (CNN)

The CNN uses convolutional layers to extract spatial features from images.

Architecture:
- Input: 1 × 28 × 28
- First convolutional layer: 32 filters
- Max pooling
- Second convolutional layer: 64 filters
- Max pooling
- Flatten layer: 3,136 features
- Fully connected layer: 128 neurons
- Output: 10 classes

## 6. Training Configuration

Both models were trained using:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Cross-Entropy Loss
- Batch size: 128
- Training epochs: 5

The models were evaluated using a separate validation dataset during training and an untouched test dataset for final evaluation.

## 7. Experimental Results

| Metric | ANN | CNN |
|---|---:|---:|
| Best validation accuracy | 87.08% | 90.52% |
| Test accuracy | 86.72% | 90.31% |

The CNN achieved 3.59 percentage points higher test accuracy than the ANN.

### Category-Level Analysis

The CNN achieved higher classification accuracy in 9 out of 10 clothing categories.

The Shirt category was particularly challenging for both models.

The ANN performed slightly better than the CNN on Sneaker classification.

Confusion matrices were used to investigate classification errors and compare model performance across individual categories.

## 8. Key Findings

- Both neural network architectures successfully learned to classify Fashion-MNIST images.
- The CNN achieved higher overall test accuracy.
- Convolutional layers helped the model learn spatial image features.
- Visually similar categories, particularly Shirt, T-shirt, Pullover, and Coat, presented classification challenges.
- The CNN performed better in most individual categories, although it did not outperform the ANN in every category.

## 9. Conclusion

This project provided practical experience in implementing and evaluating deep learning models for image classification.

The experimental results showed that the CNN outperformed the fully connected ANN on the Fashion-MNIST test dataset, achieving 90.31% test accuracy compared with 86.72% for the ANN.

Through this project, I gained hands-on experience with PyTorch, neural network architectures, model training, validation, evaluation, and error analysis.

## 10. Future Improvements

Potential improvements include:
- Experimenting with different CNN architectures.
- Testing different learning rates and batch sizes.
- Applying data augmentation.
- Investigating methods to improve classification of visually similar clothing categories.
- Comparing performance across multiple random seeds.

## 11. Project Structure

```text
fashion-ann-cnn/
├── Fashion_ANN_CNN_Project.ipynb
├── README.md
├── models/
└── results/
```

## 12. Acknowledgements

Dataset: Fashion-MNIST, Zalando Research.

This project was developed as an independent practical deep learning project to strengthen my understanding of neural networks and computer vision.
