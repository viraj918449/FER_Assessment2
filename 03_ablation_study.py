import os
import importlib
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)


# ==============================
# 1. IMPORT FILE 01 AND FILE 02
# ==============================

data_pipeline = importlib.import_module("01_data_pipeline")
baseline_mod = importlib.import_module("02_baseline_cnn")

get_dataloaders = data_pipeline.get_dataloaders
BaselineCNN = baseline_mod.BaselineCNN
train_one_epoch = baseline_mod.train_one_epoch
evaluate = baseline_mod.evaluate


# ==============================
# 2. CONFIGURATION
# ==============================

MODELS_DIR = "models"
RESULTS_DIR = "results"

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
SEED = 42

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================
# 3. IMPROVED CNN MODELS
# ==============================

class RegularisedCNN(nn.Module):
    """
    Baseline CNN with Batch Normalization
    and Dropout.
    """

    def __init__(self, num_classes, dropout_rate=0.4):

        super(RegularisedCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(dropout_rate),

            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),

            nn.Dropout(dropout_rate),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


class DeeperCNN(nn.Module):
    """
    Four convolutional blocks:
    32 -> 64 -> 128 -> 256 filters.
    """

    def __init__(self, num_classes):

        super(DeeperCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1: 48x48 -> 24x24
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 24x24 -> 12x12
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 12x12 -> 6x6
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4: 6x6 -> 3x3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 3 * 3, 256),
            nn.ReLU(),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# ==============================
# 4. COMPUTE CLASS WEIGHTS
# ==============================

def compute_class_weights(train_loader, num_classes):

    counts = torch.zeros(num_classes, dtype=torch.float)

    for _, labels in train_loader:

        for label in labels:
            counts[label] += 1

    weights = counts.sum() / (
        num_classes * torch.clamp(counts, min=1.0)
    )

    return weights.to(device)


# ==============================
# 5. RUN ONE EXPERIMENT
# ==============================

def run_experiment(
    name,
    model,
    train_loader,
    val_loader,
    criterion
):

    set_seed()

    model = model.to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_accuracy = -1.0
    best_state = None
    best_metrics = None

    print(f"\n========== {name} ==========")

    for epoch in range(1, EPOCHS + 1):

        # Train
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Validate
        val_loss, val_accuracy, labels, predictions = evaluate(
            model,
            val_loader,
            criterion
        )

        # Save the best model using validation accuracy
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            precision, recall, f1, _ = (
                precision_recall_fscore_support(
                    labels,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            )

            best_metrics = {
                "Experiment": name,
                "Val_Loss": round(val_loss, 4),
                "Val_Accuracy (%)": round(
                    val_accuracy * 100, 2
                ),
                "Macro_Precision (%)": round(
                    precision * 100, 2
                ),
                "Macro_Recall (%)": round(
                    recall * 100, 2
                ),
                "Macro_F1 (%)": round(
                    f1 * 100, 2
                ),
                "Parameters": sum(
                    p.numel()
                    for p in model.parameters()
                    if p.requires_grad
                )
            }

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:

            print(
                f"Epoch [{epoch}/{EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy * 100:.2f}% | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_accuracy * 100:.2f}%"
            )

    print(
        f"\nBest Validation Accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    return best_metrics, best_state


# ==============================
# 6. PLOT EXPERIMENT COMPARISON
# ==============================

def plot_ablation_comparison(df):

    metrics = [
        "Val_Accuracy (%)",
        "Macro_Precision (%)",
        "Macro_Recall (%)",
        "Macro_F1 (%)"
    ]

    x = np.arange(len(df))
    width = 0.2

    plt.figure(figsize=(12, 6))

    for i, metric in enumerate(metrics):

        plt.bar(
            x + (i - 1.5) * width,
            df[metric],
            width,
            label=metric.replace(" (%)", "")
        )

    plt.xticks(
        x,
        df["Experiment"],
        rotation=20,
        ha="right"
    )

    plt.ylabel("Score (%)")
    plt.title("CNN Ablation Study Comparison")

    plt.ylim(0, 100)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    save_path = os.path.join(
        RESULTS_DIR,
        "ablation_comparison.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("Saved comparison chart:", save_path)


# ==============================
# 7. MAIN FUNCTION
# ==============================

def main():

    set_seed()

    print("Using device:", device)

    # Load datasets with the same validation split
    train_clean, val_loader, test_loader, class_names = (
        get_dataloaders(
            batch_size=BATCH_SIZE,
            augment_train=False,
            seed=SEED
        )
    )

    train_aug, _, _, _ = get_dataloaders(
        batch_size=BATCH_SIZE,
        augment_train=True,
        seed=SEED
    )

    num_classes = len(class_names)

    print("\nClasses:", class_names)

    results = []
    saved_models = {}

    # --------------------------------
    # Experiment 0: Baseline CNN
    # --------------------------------

    set_seed()

    model = BaselineCNN(num_classes)

    metrics, state = run_experiment(
        "Baseline CNN",
        model,
        train_clean,
        val_loader,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Baseline CNN"] = (
        "baseline",
        state
    )

    # --------------------------------
    # Experiment 1: Data Augmentation
    # --------------------------------

    set_seed()

    model = BaselineCNN(num_classes)

    metrics, state = run_experiment(
        "Data Augmentation",
        model,
        train_aug,
        val_loader,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Data Augmentation"] = (
        "baseline",
        state
    )

    # --------------------------------
    # Experiment 2: BatchNorm + Dropout
    # --------------------------------

    set_seed()

    model = RegularisedCNN(
        num_classes,
        dropout_rate=0.4
    )

    metrics, state = run_experiment(
        "BatchNorm + Dropout",
        model,
        train_clean,
        val_loader,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["BatchNorm + Dropout"] = (
        "regularised",
        state
    )

    # --------------------------------
    # Experiment 3: Deeper CNN
    # --------------------------------

    set_seed()

    model = DeeperCNN(num_classes)

    metrics, state = run_experiment(
        "Deeper CNN",
        model,
        train_clean,
        val_loader,
        nn.CrossEntropyLoss()
    )

    results.append(metrics)

    saved_models["Deeper CNN"] = (
        "deeper",
        state
    )

    # --------------------------------
    # Experiment 4: Weighted Loss
    # --------------------------------

    class_weights = compute_class_weights(
        train_clean,
        num_classes
    )

    set_seed()

    model = BaselineCNN(num_classes)

    metrics, state = run_experiment(
        "Weighted Loss",
        model,
        train_clean,
        val_loader,
        nn.CrossEntropyLoss(weight=class_weights)
    )

    results.append(metrics)

    saved_models["Weighted Loss"] = (
        "baseline",
        state
    )

    # ==============================
    # 8. SAVE RESULTS TABLE
    # ==============================

    df = pd.DataFrame(results)

    csv_path = os.path.join(
        RESULTS_DIR,
        "ablation_results.csv"
    )

    df.to_csv(csv_path, index=False)

    print("\n========== ABLATION STUDY RESULTS ==========")

    print(df.to_string(index=False))

    print("\nSaved results table:", csv_path)

    # Plot comparison
    plot_ablation_comparison(df)

    # ==============================
    # 9. SELECT BEST MODEL
    # ==============================

    best_index = df["Val_Accuracy (%)"].idxmax()

    best_name = df.loc[best_index, "Experiment"]

    best_arch, best_state = saved_models[best_name]

    print("\nSelected Best Model:", best_name)

    print(
        "Best Validation Accuracy:",
        df.loc[best_index, "Val_Accuracy (%)"],
        "%"
    )

    # ==============================
    # 10. SAVE BEST MODEL
    # ==============================

    best_model_path = os.path.join(
        MODELS_DIR,
        "best_fer_model.pth"
    )

    model_config = {
        "architecture": best_arch,
        "image_size": 48,
        "input_channels": 1
    }

    if best_arch == "regularised":
        model_config["dropout_rate"] = 0.4

    torch.save(
        {
            "model_state_dict": best_state,
            "class_names": class_names,
            "model_config": model_config,
            "best_model_name": best_name,
            "best_val_accuracy": float(
                df.loc[best_index, "Val_Accuracy (%)"]
            )
        },
        best_model_path
    )

    print("\nBest model saved:", best_model_path)

    # ==============================
    # 11. FINAL TEST EVALUATION
    # ==============================

    # Recreate the selected architecture
    if best_arch == "regularised":

        winner_model = RegularisedCNN(
            num_classes,
            dropout_rate=0.4
        )

    elif best_arch == "deeper":

        winner_model = DeeperCNN(num_classes)

    else:

        winner_model = BaselineCNN(num_classes)

    winner_model.load_state_dict(best_state)
    winner_model = winner_model.to(device)

    # Test set is used only once after model selection
    test_loss, test_accuracy, test_labels, test_predictions = (
        evaluate(
            winner_model,
            test_loader,
            nn.CrossEntropyLoss()
        )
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
    print(f"Test Loss       : {test_loss:.4f}")
    print(f"Test Accuracy   : {test_accuracy * 100:.2f}%")
    print(f"Macro Precision : {test_precision * 100:.2f}%")
    print(f"Macro Recall    : {test_recall * 100:.2f}%")
    print(f"Macro F1-Score  : {test_f1 * 100:.2f}%")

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

    # Save final test results
    test_results = pd.DataFrame([
        {
            "Best Model": best_name,
            "Test Loss": round(test_loss, 4),
            "Test Accuracy (%)": round(
                test_accuracy * 100, 2
            ),
            "Macro Precision (%)": round(
                test_precision * 100, 2
            ),
            "Macro Recall (%)": round(
                test_recall * 100, 2
            ),
            "Macro F1 (%)": round(
                test_f1 * 100, 2
            )
        }
    ])

    test_results.to_csv(
        os.path.join(RESULTS_DIR, "final_test_results.csv"),
        index=False
    )

    print("\nTask 2 completed successfully.")


# ==============================
# 12. RUN PROGRAM
# ==============================

if __name__ == "__main__":
    main()