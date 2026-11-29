# Published checkpoints

| File | Trainable parameters | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| `ann_model.pth` | 109,386 | 87.12% (5,227/6,000) | 86.72% (8,672/10,000) |
| `cnn_model.pth` | 421,642 | 90.85% (5,451/6,000) | 90.31% (9,031/10,000) |

Both files are PyTorch `state_dict` exports of the final (fifth) training epoch from the historical experiment. The fifth epoch was also the peak validation epoch in the recorded logs. The historical `best_*.pth` filenames referred to in-memory exports at the end of training.

The scores above were verified by loading the published weights into the matching architectures and running inference. Validation uses the 6,000-example seed-42 split of the official training set. Test evaluation uses the 10,000-example official test set. The models take batches of grayscale `1 × 28 × 28` images scaled to `[0, 1]` with `ToTensor()` and return ten logits in Fashion-MNIST class order.

Run `python evaluate.py` from the repository root for test evaluation. See the [root README](../README.md) for setup and export instructions.
