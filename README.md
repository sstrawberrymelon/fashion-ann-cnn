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
- Pandas (historical notebook)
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
- Trainable parameters: 109,386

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
- Trainable parameters: 421,642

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
| Best validation accuracy | 87.12% | 90.85% |
| Test accuracy | 86.72% | 90.31% |

The CNN achieved 3.59 percentage points higher test accuracy in this run. It also had about 3.85 times as many trainable parameters. The difference reflects the two configurations tested and cannot isolate the effect of convolution from the effect of model capacity.

The published files in [models/](models/) contain the final (fifth) epoch weights. The fifth epoch also had the highest recorded validation accuracy for both models in the historical notebook. CPU inference with the published files reproduced the test scores above and the validation scores on the seed-42 split. The updated training notebook is for future experiments. The stored outputs in the historical notebook document the published run.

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

## 11. Reproduce the published evaluation

From the repository root, use Python 3.12 to create a virtual environment and install the tested dependencies. The optional CPU wheel index avoids installing CUDA packages on Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python evaluate.py --output-dir evaluation
```

The script loads both published checkpoints on CPU and evaluates all 10,000 official test images in inference mode. The first run downloads Fashion-MNIST into `data/`. Use `--data-dir /path/to/data` to reuse an existing dataset cache. If you omit `--output-dir`, the script only prints the scores.

```text
ANN: 86.72% (8,672/10,000)
CNN: 90.31% (9,031/10,000)
```

The `evaluation/` directory contains a category CSV and two labeled confusion matrices. The repository's published results are in [results/](results/).

### Train the models in a future experiment

Open [Train_Fashion_ANN_CNN.ipynb](notebooks/Train_Fashion_ANN_CNN.ipynb) in Jupyter with the environment above and a Python kernel from that environment. Install `ipykernel` in the virtual environment if your Jupyter setup needs a kernel. Start in the repository root or `notebooks/`.

In Colab, open the training notebook and run the following in a setup cell. It uses Colab's preinstalled PyTorch and torchvision pair.

```python
!git clone https://github.com/sstrawberrymelon/fashion-ann-cnn.git
%cd fashion-ann-cnn
```

Use a checkout containing the training notebook and shared modules. The notebook selects CUDA when available and otherwise runs on CPU. The Colab ZIP download is optional and disabled by default.

Future runs use split seed 42 and training seed 42 for initialization and batch order. Each uses its own directory under `training_runs/`, saves the final epoch, then reloads those weights for test evaluation. Training metrics can vary across devices and library versions.

## 12. Project Structure

```text
fashion-ann-cnn/
├── README.md
├── requirements.txt
├── evaluate.py
├── fashion_mnist.py
├── notebooks/
│   ├── Fashion_ANN_CNN_Project.ipynb
│   ├── Train_Fashion_ANN_CNN.ipynb
│   └── README.md
├── models/
│   ├── ann_model.pth
│   ├── cnn_model.pth
│   └── README.md
└── results/
    ├── ann_confusion_matrix.png
    ├── cnn_confusion_matrix.png
    ├── category_analysis.csv
    └── README.md
```

## 13. Acknowledgements

Dataset: Fashion-MNIST, Zalando Research.

This project was developed as an independent practical deep learning project to strengthen my understanding of neural networks and computer vision.
