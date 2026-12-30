import os
import random
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# 1. Configuration & Paths
# ---------------------------------------------------------

DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
RESULTS_DIR = os.path.join("results", "01_data_pipeline")

BATCH_SIZE = 64
IMG_SIZE = 48
VAL_SPLIT = 0.15
SEED = 42

EXPECTED_CLASSES = {
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
}

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------
# 2. Reproducibility
# ---------------------------------------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------
# 3. Transforms (Preprocessing)
# ---------------------------------------------------------

def get_transforms(augment=False):
    """Preprocessing for FER2013 48x48 grayscale images."""

    transform_list = [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
    ]

    # Data augmentation (used for training only)
    if augment:
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.9, 1.1)
            ),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15
            ),
        ])

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])

    if augment:
        transform_list.append(
            transforms.RandomErasing(
                p=0.15,
                scale=(0.02, 0.08),
                ratio=(0.5, 2.0),
                value=0
            )
        )

    return transforms.Compose(transform_list)


# ---------------------------------------------------------
# 4. Dataset Validation
# ---------------------------------------------------------

def validate_datasets(train_dataset, test_dataset):

    train_classes = set(train_dataset.classes)
    test_classes = set(test_dataset.classes)
    expected_classes = {name.casefold() for name in EXPECTED_CLASSES}
    normalized_train_classes = {name.casefold() for name in train_classes}
    normalized_test_classes = {name.casefold() for name in test_classes}

    if normalized_train_classes != expected_classes:
        raise ValueError(
            f"Training classes are incorrect.\n"
            f"Expected: {sorted(EXPECTED_CLASSES)}\n"
            f"Found: {sorted(train_classes)}"
        )

    if normalized_train_classes != normalized_test_classes:
        raise ValueError(
            "Training and testing class folders do not match."
        )

    train_counts = np.bincount(
        train_dataset.targets,
        minlength=len(train_dataset.classes)
    )

    test_counts = np.bincount(
        test_dataset.targets,
        minlength=len(test_dataset.classes)
    )

    if np.any(train_counts == 0) or np.any(test_counts == 0):
        raise ValueError(
            "Every emotion class must contain images in both datasets."
        )


# ---------------------------------------------------------
# 5. DataLoader Factory (Task 1 & Task 2)
# ---------------------------------------------------------

def get_dataloaders(
    batch_size=BATCH_SIZE,
    val_split=VAL_SPLIT,
    augment_train=False,
    seed=SEED
):
    """
    Loads FER2013 datasets and creates a stratified
    training/validation split.

    Returns:
    train_loader, val_loader, test_loader, class_names
    """

    if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(TEST_DIR):
        raise FileNotFoundError(
            f"Dataset folders not found. Ensure '{TRAIN_DIR}' "
            f"and '{TEST_DIR}' exist."
        )

    if not 0 < val_split < 1:
        raise ValueError("val_split must be between 0 and 1.")

    # Load datasets
    train_full_aug = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=get_transforms(augment=augment_train)
    )

    train_full_clean = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=get_transforms(augment=False)
    )

    test_dataset = datasets.ImageFolder(
        root=TEST_DIR,
        transform=get_transforms(augment=False)
    )

    # Validate classes
    validate_datasets(train_full_clean, test_dataset)

    class_names = train_full_clean.classes
    total_train = len(train_full_clean)

    if total_train == 0:
        raise ValueError("Training dataset is empty.")

    # Stratified splitting maintains class proportions
    indices = np.arange(total_train)
    labels = np.array(train_full_clean.targets)

    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_split,
        random_state=seed,
        stratify=labels
    )

    # Create subsets
    train_subset = Subset(
        train_full_aug,
        train_indices.tolist()
    )

    val_subset = Subset(
        train_full_clean,
        val_indices.tolist()
    )

    # Reproducible training shuffle
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader, class_names


# ---------------------------------------------------------
# 6. Class Distribution Visualization
# ---------------------------------------------------------

def plot_class_distribution(dataset_dir, title, save_path):
    """Plots the number of images in each emotion class."""

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}"
        )

    dataset = datasets.ImageFolder(root=dataset_dir)

    classes = dataset.classes

    counts = np.bincount(
        dataset.targets,
        minlength=len(classes)
    )

    print(f"\n--- {title} ---")

    for cls, count in zip(classes, counts):
        print(f"  {cls:<10}: {count:,}")

    print(f"  {'Total':<10}: {sum(counts):,}")

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        classes,
        counts,
        color="#4F5D55",
        edgecolor="black",
        alpha=0.85
    )

    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Facial Expression Class")
    plt.ylabel("Number of Images")

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.5
    )

    offset = max(counts) * 0.01

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved distribution plot to: {save_path}")


# ---------------------------------------------------------
# 7. Sample Image Visualization
# ---------------------------------------------------------

def plot_sample_images(loader, class_names, save_path):
    """Displays one sample image from each emotion class."""

    found = {}

    for images, labels in loader:

        for img, label in zip(images, labels):

            lbl = label.item()

            if lbl not in found:

                # Convert normalized values back to [0, 1]
                img_np = img.squeeze().numpy() * 0.5 + 0.5

                found[lbl] = img_np

        if len(found) == len(class_names):
            break

    missing_classes = [
        name for i, name in enumerate(class_names)
        if i not in found
    ]

    if missing_classes:
        raise ValueError(
            f"Could not find sample images for: {missing_classes}"
        )

    plt.figure(figsize=(12, 2.5))

    for i, name in enumerate(class_names):

        plt.subplot(1, len(class_names), i + 1)

        plt.imshow(found[i], cmap="gray")

        plt.title(name, fontsize=10)
        plt.axis("off")

    plt.suptitle(
        "Sample FER2013 Images (48x48 Grayscale)",
        fontsize=12,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved sample images plot to: {save_path}")


# ---------------------------------------------------------
# 8. Run Script Directly to Inspect Data
# ---------------------------------------------------------

if __name__ == "__main__":

    set_seed()

    print("Inspecting FER2013 Dataset...")

    # Display training class distribution
    plot_class_distribution(
        TRAIN_DIR,
        "FER2013 Training Set Class Distribution",
        os.path.join(
            RESULTS_DIR,
            "train_class_distribution.png"
        )
    )

    # Display test class distribution
    plot_class_distribution(
        TEST_DIR,
        "FER2013 Test Set Class Distribution",
        os.path.join(
            RESULTS_DIR,
            "test_class_distribution.png"
        )
    )

    # Load datasets
    train_loader, val_loader, test_loader, class_names = (
        get_dataloaders()
    )

    print("\nDataLoader Split Summary:")

    print(
        f"  Train batches : {len(train_loader)} "
        f"({len(train_loader.dataset):,} images)"
    )

    print(
        f"  Val batches   : {len(val_loader)} "
        f"({len(val_loader.dataset):,} images)"
    )

    print(
        f"  Test batches  : {len(test_loader)} "
        f"({len(test_loader.dataset):,} images)"
    )

    print(f"  Classes       : {class_names}")

    # Display sample images
    plot_sample_images(
        train_loader,
        class_names,
        os.path.join(
            RESULTS_DIR,
            "sample_fer2013_images.png"
        )
    )

    print("\nDataset preparation completed successfully!")