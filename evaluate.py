"""Evaluate published Fashion-MNIST checkpoints on CPU and export results."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from fashion_mnist import ANN, CNN, CLASSES, load_dataset

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    labels, predictions = [], []
    for images, targets in loader:
        labels.extend(targets.tolist())
        predictions.extend(model(images).argmax(dim=1).tolist())
    return confusion_matrix(labels, predictions, labels=range(len(CLASSES)))


def export_results(matrices, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, matrix in matrices.items():
        fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
        ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(
            ax=ax, cmap="Blues", xticks_rotation=45
        )
        ax.set(title=f"{name} Confusion Matrix", xlabel="Predicted class", ylabel="Actual class")
        fig.savefig(output_dir / f"{name.lower()}_confusion_matrix.png", dpi=140)
        plt.close(fig)

    with (output_dir / "category_analysis.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow([
            "Category", "ANN Correct", "CNN Correct",
            "ANN Accuracy (%)", "CNN Accuracy (%)", "Better Model",
        ])
        ann, cnn = matrices["ANN"], matrices["CNN"]
        for index, category in enumerate(CLASSES):
            ann_correct, cnn_correct = ann[index, index], cnn[index, index]
            support = ann[index].sum()
            ann_accuracy = 100 * ann_correct / support
            cnn_accuracy = 100 * cnn_correct / support
            better = "CNN" if cnn_correct > ann_correct else "ANN" if ann_correct > cnn_correct else "Equal"
            writer.writerow([
                category, ann_correct, cnn_correct,
                f"{ann_accuracy:.1f}", f"{cnn_accuracy:.1f}", better,
            ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, help="Optional directory for CSV and PNG exports.")
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    loader = DataLoader(load_dataset(args.data_dir, train=False), batch_size=128)
    matrices = {}
    for name, architecture in (("ANN", ANN), ("CNN", CNN)):
        model = architecture()
        checkpoint = ROOT / "models" / f"{name.lower()}_model.pth"
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        matrix = evaluate(model, loader)
        matrices[name] = matrix
        correct, total = matrix.trace(), matrix.sum()
        print(f"{name}: {100 * correct / total:.2f}% ({correct:,}/{total:,})")

    if args.output_dir:
        export_results(matrices, args.output_dir)


if __name__ == "__main__":
    main()
