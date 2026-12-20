from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent

# EfficientNet classifier metrics extracted from sonar_classification.ipynb
epochs = list(range(1, 21))
train_loss = [
    0.4620, 0.3323, 0.2947, 0.2536, 0.2529, 0.2254, 0.2331, 0.2402,
    0.2137, 0.1978, 0.1849, 0.2208, 0.1933, 0.2291, 0.1964, 0.1837,
    0.1860, 0.1710, 0.1895, 0.2037,
]
val_accuracy = [
    0.8750, 0.8958, 0.8750, 0.8958, 0.8958, 0.8958, 0.8854, 0.9375,
    0.9271, 0.9167, 0.9271, 0.9062, 0.9375, 0.9167, 0.9479, 0.9375,
    0.9167, 0.8854, 0.9271, 0.9062,
]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs, train_loss, color="royalblue", marker="o", linewidth=2)
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True, linestyle="--", alpha=0.3)

axes[1].plot(epochs, val_accuracy, color="forestgreen", marker="s", linewidth=2)
axes[1].axhline(max(val_accuracy), color="darkorange", linestyle="--", linewidth=1.5, label=f"Best val acc = {max(val_accuracy):.4f}")
axes[1].set_title("Validation Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.8, 1.0)
axes[1].grid(True, linestyle="--", alpha=0.3)
axes[1].legend()

fig.suptitle("EfficientNet Sonar Classification Training Curves", fontsize=14, fontweight="bold")
fig.tight_layout()
out1 = ROOT / "training_loss_accuracy.png"
fig.savefig(out1, dpi=200)
print(f"Saved: {out1}")

# YOLO training metrics and validation quality from the detection run
results_csv = ROOT / "runs" / "detect" / "runs_sonar" / "yolov8n_sonar" / "results.csv"
df = pd.read_csv(results_csv)

fig2, axes2 = plt.subplots(2, 2, figsize=(14, 9))

if "train/box_loss" in df.columns:
    axes2[0, 0].plot(df["epoch"], df["train/box_loss"], color="tab:blue", marker="o", label="Train Box Loss")
    axes2[0, 0].plot(df["epoch"], df["val/box_loss"], color="tab:orange", marker="s", label="Val Box Loss")
    axes2[0, 0].set_title("YOLO Box Loss")
    axes2[0, 0].set_xlabel("Epoch")
    axes2[0, 0].set_ylabel("Loss")
    axes2[0, 0].legend()
    axes2[0, 0].grid(True, linestyle="--", alpha=0.3)

if "metrics/mAP50(B)" in df.columns:
    axes2[0, 1].plot(df["epoch"], df["metrics/mAP50(B)"], color="tab:green", marker="o")
    axes2[0, 1].set_title("mAP50")
    axes2[0, 1].set_xlabel("Epoch")
    axes2[0, 1].set_ylabel("mAP50")
    axes2[0, 1].grid(True, linestyle="--", alpha=0.3)

if "metrics/precision(B)" in df.columns:
    axes2[1, 0].plot(df["epoch"], df["metrics/precision(B)"], color="tab:purple", marker="o", label="Precision")
    axes2[1, 0].plot(df["epoch"], df["metrics/recall(B)"], color="tab:red", marker="s", label="Recall")
    axes2[1, 0].set_title("Precision and Recall")
    axes2[1, 0].set_xlabel("Epoch")
    axes2[1, 0].set_ylabel("Score")
    axes2[1, 0].legend()
    axes2[1, 0].grid(True, linestyle="--", alpha=0.3)

if "train/cls_loss" in df.columns:
    axes2[1, 1].plot(df["epoch"], df["train/cls_loss"], color="tab:brown", marker="o", label="Train Cls Loss")
    axes2[1, 1].plot(df["epoch"], df["val/cls_loss"], color="tab:cyan", marker="s", label="Val Cls Loss")
    axes2[1, 1].set_title("Classification Loss")
    axes2[1, 1].set_xlabel("Epoch")
    axes2[1, 1].set_ylabel("Loss")
    axes2[1, 1].legend()
    axes2[1, 1].grid(True, linestyle="--", alpha=0.3)

fig2.suptitle("YOLOv8 Sonar Detection Training Metrics", fontsize=14, fontweight="bold")
fig2.tight_layout()
out2 = ROOT / "yolov8_detection_metrics.png"
fig2.savefig(out2, dpi=200)
print(f"Saved: {out2}")
