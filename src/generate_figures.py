import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

os.makedirs("results/figures", exist_ok=True)
CLASS_NAMES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
CLASS_NAMES_SHORT = ["Mild\nDemented", "Moderate\nDemented", "Non\nDemented", "VeryMild\nDemented"]

exp05 = {
    "train_loss": [0.5093, 0.1283, 0.0550, 0.0356, 0.0347, 0.0283, 0.0256, 0.0194, 0.0201, 0.0148],
    "train_acc":  [76.46,  94.80,  97.88,  98.66,  98.68,  98.98,  99.00,  99.37,  99.23,  99.44],
    "val_loss":   [0.2923, 0.1909, 0.2391, 0.1958, 0.2437, 0.1695, 0.2184, 0.1824, 0.1786, 0.1754],
    "val_acc":    [87.51,  92.36,  91.63,  93.32,  92.19,  94.10,  93.03,  94.37,  94.31,  94.59],
    "cm": np.array([
        [1723,    2,   35,   32],
        [   5, 1284,    1,    3],
        [  15,    3, 1805,   97],
        [  32,    2,  141, 1617]
    ])
}

exp07 = {
    "train_loss": [0.7534, 0.4224, 0.2080, 0.0991, 0.0483, 0.0357, 0.0210, 0.0194, 0.0184, 0.0145,
                   0.0142, 0.0125, 0.0123, 0.0108, 0.0100, 0.0094, 0.0080, 0.0076, 0.0079, 0.0080],
    "train_acc":  [64.54,  81.51,  91.30,  96.25,  98.29,  98.74,  99.26,  99.32,  99.41,  99.45,
                   99.50,  99.52,  99.54,  99.59,  99.66,  99.67,  99.73,  99.72,  99.74,  99.75],
    "val_loss":   [0.6515, 0.4470, 0.4634, 0.3469, 0.3567, 0.3158, 0.3291, 0.3172, 0.2673, 0.3615,
                   0.3406, 0.4222, 0.2423, 0.2249, 0.2295, 0.2480, 0.2073, 0.3923, 0.3430, 0.2170],
    "val_acc":    [72.22,  81.34,  82.69,  87.53,  88.62,  90.38,  90.62,  90.88,  92.41,  90.59,
                   91.62,  90.56,  93.66,  93.94,  93.94,  93.84,  94.94,  91.91,  92.69,  93.66],
    "vmd_recall": [0.6330, 0.7464, 0.6937, 0.9134, 0.8688, 0.8545, 0.8688, 0.8786, 0.9250, 0.8598,
                   0.8598, 0.8187, 0.8920, 0.9161, 0.9000, 0.8848, 0.9321, 0.8429, 0.8580, 0.9625],
    "cm_acc": np.array([
        [ 431,  0,   7,  10],
        [   0, 32,   0,   0],
        [  10,  0, 1525,  65],
        [   7,  1,  72, 1040]
    ]),
    "cm_vmd": np.array([
        [ 404,  0,  11,  33],
        [   0, 32,   0,   0],
        [   5,  0, 1468, 127],
        [   2,  0,  28, 1090]
    ])
}
exp09 = {
    "train_loss": [0.8696, 0.6569, 0.5615, 0.4885, 0.4159, 0.3594, 0.3062, 0.2682, 0.2369, 0.2056,
                   0.1776, 0.1584, 0.1417, 0.1222, 0.1068, 0.0950, 0.0888, 0.0703, 0.0698, 0.0631],
    "train_acc":  [58.63,  68.74,  73.57,  77.57,  81.09,  83.95,  86.53,  88.56,  89.94,  91.38,
                   92.67,  93.54,  94.21,  95.03,  95.82,  96.22,  96.41,  97.29,  97.27,  97.62],
    "val_loss":   [0.7578, 0.6741, 0.5908, 0.4818, 0.4117, 0.3567, 0.2956, 0.2656, 0.2057, 0.1850,
                   0.1425, 0.1314, 0.1317, 0.0830, 0.0622, 0.0684, 0.0524, 0.0429, 0.0423, 0.0499],
    "val_acc":    [64.69,  68.22,  73.91,  79.00,  81.28,  85.66,  87.44,  89.69,  91.75,  93.19,
                   94.94,  94.97,  94.53,  96.97,  97.78,  97.59,  98.06,  98.66,  98.78,  98.34],
    "vmd_recall": [0.7009, 0.7964, 0.6705, 0.7821, 0.8616, 0.7795, 0.8902, 0.8196, 0.9161, 0.8875,
                   0.9116, 0.9571, 0.9732, 0.9670, 0.9839, 0.9616, 0.9893, 0.9839, 0.9804, 0.9929],
    "cm_acc": np.array([
        [446,  0,   0,   2],
        [  0, 32,   0,   0],
        [  1,  0, 1585,  14],
        [  2,  0,  37, 1081]
    ]),
    "cm_vmd": np.array([
        [441,  0,   1,   6],
        [  0, 32,   0,   0],
        [  1,  0, 1564,  35],
        [  5,  0,  14, 1101]
    ])
}

def plot_confusion_matrix(cm, title, filename, normalize=True):
    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
        vmax = 1.0
    else:
        cm_display = cm
        fmt = "d"
        vmax = cm.max()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_display, interpolation='nearest', cmap='Blues', vmin=0, vmax=vmax)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(CLASS_NAMES_SHORT)))
    ax.set_yticks(range(len(CLASS_NAMES_SHORT)))
    ax.set_xticklabels(CLASS_NAMES_SHORT, fontsize=10)
    ax.set_yticklabels(CLASS_NAMES_SHORT, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)

    thresh = cm_display.max() / 2.0
    for i in range(cm_display.shape[0]):
        for j in range(cm_display.shape[1]):
            val = cm_display[i, j]
            text = f"{val:{fmt}}" if normalize else f"{val}\n({cm[i,j]/cm.sum(axis=1)[i]:.2f})"
            ax.text(j, i, f"{val:{fmt}}", ha="center", va="center",
                    color="white" if val > thresh else "black", fontsize=10)

    ax.set_title(title, fontsize=12, pad=12)
    plt.tight_layout()
    path = f"results/figures/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

def plot_training_curves(epochs, train_loss, val_loss, train_acc, val_acc,
                          title, filename, vmd_recall=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=13)

    ep = list(range(1, len(epochs) + 1))

    # Loss
    axes[0].plot(ep, train_loss, 'b-o', markersize=4, label='Train Loss')
    axes[0].plot(ep, val_loss, 'r-o', markersize=4, label='Val Loss')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Accuracy (and optional VMD recall)
    axes[1].plot(ep, train_acc, 'b-o', markersize=4, label='Train Accuracy')
    axes[1].plot(ep, val_acc, 'r-o', markersize=4, label='Val Accuracy')
    if vmd_recall is not None:
        vmd_pct = [v * 100 for v in vmd_recall]
        axes[1].plot(ep, vmd_pct, 'g--s', markersize=4, label='VMD Recall (%)')
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()
    path = f"results/figures/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

def plot_summary_bar_chart():
    experiments = ['exp_02', 'exp_03', 'exp_04', 'exp_05', 'exp_06',
                   'exp_07\n(acc)', 'exp_07\n(VMD)', 'exp_09\n(acc)', 'exp_09\n(VMD)']
    accuracies = [60.39, 68.17, 69.35, 94.59, 98.18, 94.62, 93.56, 98.25, 98.06]
    vmd_recalls = [None, None, None, 90.0, 99.39, 92.86, 97.32, 96.52, 98.30]

    x = np.arange(len(experiments))
    width = 0.35

    fig, ax = plt.subplots(figsize=(13, 6))

    acc_vals = [a if a is not None else 0 for a in accuracies]
    vmd_vals = [v if v is not None else 0 for v in vmd_recalls]

    bars1 = ax.bar(x - width/2, acc_vals, width, label='Test/Val Accuracy (%)',
                   color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width/2, vmd_vals, width, label='VMD Recall (%)',
                   color='tomato', alpha=0.85)

    #value labels on bars
    for bar, val in zip(bars1, accuracies):
        if val is not None:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    for bar, val in zip(bars2, vmd_recalls):
        if val is not None:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel("Experiment", fontsize=11)
    ax.set_ylabel("Performance (%)", fontsize=11)
    ax.set_title("Performance Summary Across All Experiments", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(experiments, fontsize=9)
    ax.set_ylim(50, 105)
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    path = "results/figures/summary_bar_chart.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

plot_training_curves(
    epochs=exp05["train_loss"],
    train_loss=exp05["train_loss"],
    val_loss=exp05["val_loss"],
    train_acc=exp05["train_acc"],
    val_acc=exp05["val_acc"],
    title="exp_05 — Training Curves (Fine-tuning layer4, AugmentedDataset)",
    filename="exp05_training_curves.png"
)
plot_training_curves(
    epochs=exp07["train_loss"],
    train_loss=exp07["train_loss"],
    val_loss=exp07["val_loss"],
    train_acc=exp07["train_acc"],
    val_acc=exp07["val_acc"],
    vmd_recall=exp07["vmd_recall"],
    title="exp_07 — Training Curves (Clean Evaluation, Original Val/Test)",
    filename="exp07_training_curves.png"
)

plot_training_curves(
    epochs=exp09["train_loss"],
    train_loss=exp09["train_loss"],
    val_loss=exp09["val_loss"],
    train_acc=exp09["train_acc"],
    val_acc=exp09["val_acc"],
    vmd_recall=exp09["vmd_recall"],
    title="exp_09 — Training Curves (Training Augmentation, Verification Run)",
    filename="exp09_training_curves.png"
)
plot_confusion_matrix(
    cm=exp05["cm"],
    title="exp_05 — Confusion Matrix (Validation Set)",
    filename="exp05_confusion_matrix.png"
)

plot_confusion_matrix(
    cm=exp07["cm_acc"],
    title="exp_07 — Confusion Matrix: Best Accuracy Model (Test Set)",
    filename="exp07_cm_best_acc.png"
)

plot_confusion_matrix(
    cm=exp07["cm_vmd"],
    title="exp_07 — Confusion Matrix: Best VMD Recall Model (Test Set)",
    filename="exp07_cm_best_vmd.png"
)

plot_confusion_matrix(
    cm=exp09["cm_acc"],
    title="exp_09 — Confusion Matrix: Best Accuracy Model (Test Set)",
    filename="exp09_cm_best_acc.png"
)

plot_confusion_matrix(
    cm=exp09["cm_vmd"],
    title="exp_09 — Confusion Matrix: Best VMD Recall Model (Test Set)",
    filename="exp09_cm_best_vmd.png"
)
plot_summary_bar_chart()
print("\nAll figures saved to results/figures/")