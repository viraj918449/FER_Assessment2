import os
import importlib
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Import File 01
data_pipeline = importlib.import_module("01_data_pipeline")
get_dataloaders = data_pipeline.get_dataloaders


# ==============================
# 1. CONFIGURATION
# ==============================

RESULTS_DIR = os.path.join("results", "02_baseline")
MODELS_DIR = "models"

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# ==============================
# 2. SET RANDOM SEED
# ==============================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==============================
# 3. BASELINE CNN MODEL
# ==============================

class BaselineCNN(nn.Module):

    def __init__(self, num_classes):

        super(BaselineCNN, self).__init__()

        self.features = nn.Sequential(

            # First convolution block
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Second convolution block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Third convolution block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# ==============================
# 4. TRAIN ONE EPOCH
# ==============================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0
    all_labels = []
    all_predictions = []

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

    epoch_loss = total_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return epoch_loss, epoch_accuracy


# ==============================
# 5. EVALUATE MODEL
# ==============================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    epoch_loss = total_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return epoch_loss, epoch_accuracy, all_labels, all_predictions


# ==============================
# 6. PLOT TRAINING CURVES
# ==============================

def plot_training_curves(history):

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, history["train_loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(RESULTS_DIR, "baseline_loss_curve.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # Accuracy curve
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, history["train_accuracy"], label="Training Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(RESULTS_DIR, "baseline_accuracy_curve.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# ==============================
# 7. PLOT CONFUSION MATRIX
# ==============================

def plot_confusion_matrix(labels, predictions, class_names):

    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(class_names)))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    display.plot(
        cmap="Blues",
        xticks_rotation=45,
        ax=ax,
        values_format="d"
    )

    plt.title("Baseline CNN - Validation Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(RESULTS_DIR, "baseline_confusion_matrix.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# ==============================
# 8. MAIN FUNCTION
# ==============================

def main():

    # Load datasets
    train_loader, val_loader, test_loader, class_names = (
        get_dataloaders(
            batch_size=BATCH_SIZE,
            augment_train=False,
            seed=SEED
        )
    )

    num_classes = len(class_names)

    print("\nClasses:", class_names)
    print("Number of classes:", num_classes)

    # Create model
    model = BaselineCNN(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Store training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    best_val_accuracy = 0.0

    checkpoint_path = os.path.join(
        MODELS_DIR,
        "baseline_cnn.pth"
    )

    print("\nStarting Baseline CNN Training...\n")

    # Training loop
    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy * 100:.2f}%"
        )

        # Save the best model using validation accuracy
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "model_config": {
                        "architecture": "BaselineCNN",
                        "input_channels": 1,
                        "image_size": 48,
                        "fc_features": 256
                    },
                    "best_val_accuracy": best_val_accuracy
                },
                checkpoint_path
            )

    print("\nTraining completed.")

    print(
        f"Best Validation Accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    # Plot training history
    plot_training_curves(history)

    # ==============================
    # 9. LOAD BEST MODEL
    # ==============================

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("\nBest model loaded successfully.")

    # Evaluate on validation data
    # Test data is intentionally kept untouched here.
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

    print("\n========== VALIDATION RESULTS ==========")

    print(f"Validation Loss     : {val_loss:.4f}")
    print(f"Accuracy            : {val_accuracy * 100:.2f}%")
    print(f"Macro Precision     : {precision * 100:.2f}%")
    print(f"Macro Recall        : {recall * 100:.2f}%")
    print(f"Macro F1-Score      : {f1 * 100:.2f}%")

    print("\nClassification Report:\n")

    print(
        classification_report(
            labels,
            predictions,
            labels=list(range(num_classes)),
            target_names=class_names,
            zero_division=0
        )
    )

    # Plot validation confusion matrix
    plot_confusion_matrix(
        labels,
        predictions,
        class_names
    )

    print("\nSaved model:", checkpoint_path)
    print("Results saved in:", RESULTS_DIR)


# ==============================
# 10. RUN PROGRAM
# ==============================

if __name__ == "__main__":
    main()