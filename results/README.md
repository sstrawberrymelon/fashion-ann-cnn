# Experimental Results

This folder contains the evaluation results of the ANN and CNN models trained on Fashion-MNIST.

## Test Performance

| Model | Test Accuracy |
|-------|---------------|
| ANN | 86.72% |
| CNN | 90.31% |

The CNN achieved 3.59 percentage points higher test accuracy than the ANN.

## Files

- category_analysis.csv: Performance comparison across the 10 clothing categories.
- ann_confusion_matrix.png: ANN classification results.
- cnn_confusion_matrix.png: CNN classification results.

The CNN performed better in 9 out of 10 clothing categories, while both models found Shirt classification particularly challenging.

The plots and rounded CSV are rendered from the original published checkpoints with `evaluate.py`. They preserve the original correct counts and class comparisons. The matrices show the actual class on the vertical axis and the predicted class on the horizontal axis.
