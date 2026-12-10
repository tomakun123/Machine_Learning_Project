import os

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

'''
All plots for Section E (results) and Section F (conclusion) --> shared by every model

Every results table passed in here has the same columns:
    - Model
    - Transformation
    - Reg Param ("C" or "alpha")
    - Reg Value, Features,
    - Train / Val Accuracy
    - Precision
    - Recall, 
    - F1

Figures are saved to src/Figures (not shown in external window)
'''

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Figures")

# REMEMBER: C and alpha regularize in OPPOSITE directions --> axis label depends on which one is used
REG_LABELS = {
    "C": "C (smaller = stronger regularization)",
    "alpha": "alpha (larger = stronger regularization)",
}

def save_figure(fig, filename):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)  # free the figure so many plots don't pile up in memory
    print("Saved:", path)

def plot_accuracy_vs_regularization(results, baseline):
    '''
    Section E: one panel per transformation | train and validation accuracy vs the regularization value
    
    Patterns:
        - growing gap between the two lines --> overfitting (high variance)
        - both lines stuck near the baseline --> underfitting (high bias), (or no signal)
    '''
    model_name = results["Model"].iloc[0]
    reg_param = results["Reg Param"].iloc[0]
    transformations = results["Transformation"].unique()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)

    for ax, name in zip(axes.ravel(), transformations):
        subset = results[results["Transformation"] == name]

        ax.plot(subset["Reg Value"], subset["Train Accuracy"], marker="o", label="Train")
        ax.plot(subset["Reg Value"], subset["Val Accuracy"], marker="o", label="Validation")
        ax.axhline(baseline, color="gray", linestyle="--", label="Always up (validation)")

        ax.set_xscale("log")  # values are spaced by factors of 10
        ax.set_title(f"{name} ({subset['Features'].iloc[0]} features)")
        ax.set_xlabel(REG_LABELS[reg_param])
        ax.set_ylabel("Accuracy")
        ax.grid(True)

    axes[0, 0].legend()
    fig.suptitle(f"{model_name}: Accuracy vs Regularization")
    fig.tight_layout()

    save_figure(fig, f"{model_name.lower().replace(' ', '_')}_accuracy_vs_{reg_param}.png")

def plot_model_comparison(all_results, baseline):
    '''
    Section F (key findings chart): best validation accuracy for every model x transformation
    --> "best" = highest validation accuracy over its 6 regularization values
    '''
    best = all_results.groupby(["Transformation", "Model"], sort=False)["Val Accuracy"].max()
    table = best.unstack("Model")  # rows = transformations, columns = models

    fig, ax = plt.subplots(figsize=(9, 5))
    table.plot(kind="bar", ax=ax, rot=0)
    ax.axhline(baseline, color="gray", linestyle="--", label="Always up (validation)")

    ax.set_ylim(0.45, max(0.65, table.max().max() + 0.02))  # zoom in, all accuracies sit near 50-60%
    ax.set_xlabel("Transformation")
    ax.set_ylabel("Best validation accuracy")
    ax.set_title("Best Validation Accuracy by Model and Transformation")
    ax.legend()
    ax.grid(True, axis="y")

    save_figure(fig, "model_comparison.png")

def plot_confusion_matrix(y_true, y_pred, title, filename):
    '''
    Section F (key findings chart): where the final model goes wrong (rows = actual, columns = predicted)
     - used on the TEST set only once, after the final model is chosen
    '''
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["Down (0)", "Up (1)"], cmap="Blues", ax=ax)
    ax.set_title(title)

    save_figure(fig, filename)