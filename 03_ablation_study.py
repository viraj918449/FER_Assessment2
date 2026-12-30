
import os
import random
import importlib
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================================
# 1. IMPORT EXISTING FILES
# =====================================================

data_pipeline = importlib.import_module("01_data_pipeline")
baseline_mod = importlib.import_module("02_baseline_cnn")

get_dataloaders = data_pipeline.get_dataloaders
BaselineCNN = baseline_mod.BaselineCNN
train_one_epoch = baseline_mod.train_one_epoch
evaluate = baseline_mod.evaluate

device = baseline_mod.device


# =====================================================
# 2. CONFIGURATION
# =====================================================

BATCH_SIZE = 64
EPOCHS = 45
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
PATIENCE = 9
SEED = 42

RESULTS_DIR = os.path.join("results", "03_ablation")
HISTORY_DIR = os.path.join(RESULTS_DIR, "training_history")
COMPARISON_DIR = os.path.join(
    RESULTS_DIR,
    "comparison_and_evaluation"
)
MODELS_DIR = "models"

os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(COMPARISON_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# =====================================================
# 3. REPRODUCIBILITY
# =====================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BatchNormCNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        return self.classifier(self.features(x))


class DropoutCNN(nn.Module):

    def __init__(self, num_classes, dropout_rate=0.3):

        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        return self.classifier(self.features(x))


# =====================================================
# 5. IMPROVED DEEPER CNN
# =====================================================

class DeeperCNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        return self.classifier(x)


# =====================================================
# 6. COMPUTE CLASS WEIGHTS
# =====================================================

def compute_class_weights(train_loader, num_classes):

    counts = torch.zeros(num_classes)

    for _, labels in train_loader:

        counts += torch.bincount(
            labels,
            minlength=num_classes
        ).float()

    # Square-root inverse frequency gives less
    # aggressive weights than ordinary inverse frequency.

    weights = torch.sqrt(
        counts.sum() / torch.clamp(counts, min=1)
    )

    weights = weights / weights.mean()

    return weights.to(device)


# =====================================================
# 7. MODEL PARAMETER COUNT
# =====================================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# =====================================================
# 8. PLOT TRAINING HISTORY
# =====================================================

def plot_history(history, name):

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs,
        history["train_accuracy"],
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(name)
    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_").replace("+", "and")

    plt.savefig(
        os.path.join(
            HISTORY_DIR,
            f"{safe_name}_history.png"
        ),
        dpi=300
    )

    plt.close()


# =====================================================
# 9. RUN ONE EXPERIMENT
# =====================================================

def run_experiment(
    name,
    model,
    train_loader,
    val_loader,
    class_names,
    criterion,
    learning_rate=LEARNING_RATE
):

    model = model.to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    best_accuracy = -1.0
    best_state = None
    best_epoch = 0

    best_val_loss = float("inf")
    patience_counter = 0

    print(f"\n========== {name} ==========")

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy, labels, predictions = evaluate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy * 100:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        # Save best model according to validation accuracy

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        # Early stopping monitors validation loss

        if val_loss < best_val_loss - 0.0001:

            best_val_loss = val_loss
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # Restore the best accuracy checkpoint

    model.load_state_dict(best_state)

    val_loss, val_accuracy, labels, predictions = evaluate(
        model,
        val_loader,
        criterion
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    metrics = {

        "Experiment": name,

        "Best Epoch": best_epoch,

        "Val Loss": round(val_loss, 4),

        "Val Accuracy (%)": round(
            val_accuracy * 100, 2
        ),

        "Macro Precision (%)": round(
            precision * 100, 2
        ),

        "Macro Recall (%)": round(
            recall * 100, 2
        ),

        "Macro F1 (%)": round(
            f1 * 100, 2
        ),

        "Parameters": count_parameters(model)
    }

    plot_history(history, name)

    print("\nBest validation accuracy:", round(best_accuracy * 100, 2), "%")

    return metrics, best_state


# =====================================================
# 10. CREATE FRESH DATA LOADERS
# =====================================================

def create_loaders(augment=False):

    return get_dataloaders(
        batch_size=BATCH_SIZE,
        augment_train=augment,
        seed=SEED
    )


# =====================================================
# 11. MAIN FUNCTION
# =====================================================

def main():

    results = []
    saved_models = {}

    print("Using device:", device)

    # -------------------------------------------------
    # Experiment 0: Common Task 2 reference baseline
    # -------------------------------------------------

    set_seed()

    train_loader, val_loader, test_loader, class_names = (
        create_loaders(augment=False)
    )

    num_classes = len(class_names)

    print("\nClasses:", class_names)

    model = BaselineCNN(num_classes)

    metrics, state = run_experiment(
        "Baseline CNN",
        model,
        train_loader,
        val_loader,
        class_names,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Baseline CNN"] = (
        "baseline",
        state
    )

    # -------------------------------------------------
    # Experiment 1: Data Augmentation
    # -------------------------------------------------

    set_seed()

    train_loader, val_loader, _, _ = create_loaders(
        augment=True
    )

    model = BaselineCNN(num_classes)

    metrics, state = run_experiment(
        "Data Augmentation",
        model,
        train_loader,
        val_loader,
        class_names,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Data Augmentation"] = (
        "baseline",
        state
    )

    # -------------------------------------------------
    # Experiment 2: Batch Normalisation only
    # -------------------------------------------------

    set_seed()

    train_loader, val_loader, _, _ = create_loaders(
        augment=False
    )

    model = BatchNormCNN(num_classes)

    metrics, state = run_experiment(
        "Batch Normalisation",
        model,
        train_loader,
        val_loader,
        class_names,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Batch Normalisation"] = (
        "batchnorm",
        state
    )

    # -------------------------------------------------
    # Experiment 3: Dropout only
    # -------------------------------------------------

    set_seed()

    train_loader, val_loader, _, _ = create_loaders(
        augment=False
    )

    model = DropoutCNN(
        num_classes,
        dropout_rate=0.3
    )

    metrics, state = run_experiment(
        "Dropout Regularisation",
        model,
        train_loader,
        val_loader,
        class_names,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Dropout Regularisation"] = (
        "dropout",
        state
    )

    # -------------------------------------------------
    # Experiment 4: Deeper CNN
    # -------------------------------------------------

    set_seed()

    train_loader, val_loader, _, _ = create_loaders(
        augment=False
    )

    model = DeeperCNN(num_classes)

    metrics, state = run_experiment(
        "Deeper CNN",
        model,
        train_loader,
        val_loader,
        class_names,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Deeper CNN"] = (
        "deeper",
        state
    )

    # -------------------------------------------------
    # Experiment 5: Weighted Loss
    # -------------------------------------------------

    set_seed()

    train_loader, val_loader, _, _ = create_loaders(
        augment=False
    )

    class_weights = compute_class_weights(
        train_loader,
        num_classes
    )

    model = BaselineCNN(num_classes)

    metrics, state = run_experiment(
        "Weighted Loss",
        model,
        train_loader,
        val_loader,
        class_names,
        nn.CrossEntropyLoss(weight=class_weights)
    )

    results.append(metrics)

    saved_models["Weighted Loss"] = (
        "baseline",
        state
    )

    # -------------------------------------------------
    # Experiment 6: Reduced learning rate
    # -------------------------------------------------

    set_seed()

    train_loader, val_loader, _, _ = create_loaders(
        augment=False
    )

    model = BaselineCNN(num_classes)

    metrics, state = run_experiment(
        "Reduced Learning Rate (AdamW)",
        model,
        train_loader,
        val_loader,
        class_names,
        nn.CrossEntropyLoss(),
        learning_rate=LEARNING_RATE / 2
    )

    results.append(metrics)

    saved_models["Reduced Learning Rate (AdamW)"] = (
        "baseline",
        state
    )

    # =================================================
    # 12. SAVE RESULTS TABLE
    # =================================================

    df = pd.DataFrame(results)

    csv_path = os.path.join(
        COMPARISON_DIR,
        "ablation_results.csv"
    )

    df.to_csv(csv_path, index=False)

    print("\n========== ABLATION STUDY RESULTS ==========")

    print(df.to_string(index=False))

    print("\nSaved results:", csv_path)

    # =================================================
    # 13. COMPARISON GRAPH
    # =================================================

    metrics_to_plot = [
        "Val Accuracy (%)",
        "Macro Precision (%)",
        "Macro Recall (%)",
        "Macro F1 (%)"
    ]

    df_plot = df.set_index("Experiment")[
        metrics_to_plot
    ]

    ax = df_plot.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_ylabel("Score (%)")
    ax.set_title("Ablation Study: CNN Variants")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            COMPARISON_DIR,
            "ablation_comparison.png"
        ),
        dpi=300
    )

    plt.close()

    # =================================================
    # 14. SELECT BEST MODEL
    # =================================================

    best_index = df["Val Accuracy (%)"].idxmax()

    best_name = df.loc[
        best_index,
        "Experiment"
    ]

    best_arch, best_state = saved_models[best_name]

    print("\nSelected Best Model:", best_name)

    print(
        "Best Validation Accuracy:",
        df.loc[best_index, "Val Accuracy (%)"],
        "%"
    )

    # =================================================
    # 15. SAVE BEST MODEL
    # =================================================

    best_model_path = os.path.join(
        MODELS_DIR,
        "best_fer_model.pth"
    )

    model_config = {
        "architecture": best_arch,
        "image_size": 48,
        "input_channels": 1
    }

    if best_arch == "dropout":
        model_config["dropout_rate"] = 0.3

    torch.save(
        {
            "model_state_dict": best_state,
            "class_names": class_names,
            "model_config": model_config,
            "best_model_name": best_name,
            "best_val_accuracy": float(
                df.loc[best_index, "Val Accuracy (%)"]
            )
        },
        best_model_path
    )

    print("\nBest model saved:", best_model_path)

    # =================================================
    # 16. FINAL TEST EVALUATION
    # =================================================

    # Load test dataset only after model selection

    _, _, test_loader, _ = create_loaders(
        augment=False
    )

    if best_arch == "batchnorm":

        winner_model = BatchNormCNN(num_classes)

    elif best_arch == "dropout":

        winner_model = DropoutCNN(
            num_classes,
            dropout_rate=0.3
        )

    elif best_arch == "deeper":

        winner_model = DeeperCNN(num_classes)

    else:

        winner_model = BaselineCNN(num_classes)

    winner_model.load_state_dict(best_state)
    winner_model = winner_model.to(device)

    test_loss, test_accuracy, test_labels, test_predictions = evaluate(
        winner_model,
        test_loader,
        nn.CrossEntropyLoss()
    )

    test_precision, test_recall, test_f1, _ = (
        precision_recall_fscore_support(
            test_labels,
            test_predictions,
            average="macro",
            zero_division=0
        )
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print("Selected Model:", best_name)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Macro Precision: {test_precision * 100:.2f}%")
    print(f"Macro Recall: {test_recall * 100:.2f}%")
    print(f"Macro F1: {test_f1 * 100:.2f}%")

    print("\nTest Classification Report:\n")

    print(
        classification_report(
            test_labels,
            test_predictions,
            labels=list(range(num_classes)),
            target_names=class_names,
            zero_division=0
        )
    )

    # Test confusion matrix

    cm = confusion_matrix(
        test_labels,
        test_predictions,
        labels=list(range(num_classes))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title("Final Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            COMPARISON_DIR,
            "final_test_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

    # Save final test metrics

    test_results = pd.DataFrame([{

        "Best Model": best_name,
        "Test Loss": round(test_loss, 4),
        "Test Accuracy (%)": round(test_accuracy * 100, 2),
        "Macro Precision (%)": round(test_precision * 100, 2),
        "Macro Recall (%)": round(test_recall * 100, 2),
        "Macro F1 (%)": round(test_f1 * 100, 2)

    }])

    test_results.to_csv(
        os.path.join(
            COMPARISON_DIR,
            "final_test_results.csv"
        ),
        index=False
    )

    print("\nAblation study completed successfully.")


if __name__ == "__main__":
    main()
