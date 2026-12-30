import os
import importlib

import cv2
import torch
import torch.nn.functional as F

from torchvision import transforms
from PIL import Image


# ==============================
# 1. IMPORT MODEL ARCHITECTURES
# ==============================

baseline_mod = importlib.import_module("02_baseline_cnn")
ablation_mod = importlib.import_module("03_ablation_study")

BaselineCNN = baseline_mod.BaselineCNN
BatchNormCNN = ablation_mod.BatchNormCNN
DropoutCNN = ablation_mod.DropoutCNN
DeeperCNN = ablation_mod.DeeperCNN


# ==============================
# 2. CONFIGURATION
# ==============================

MODEL_PATH = os.path.join(
    "models",
    "best_fer_model.pth"
)

IMG_SIZE = 48

DEFAULT_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==============================
# 3. IMAGE PREPROCESSING
# ==============================

# Same preprocessing used during training
preprocess = transforms.Compose([

    transforms.Grayscale(num_output_channels=1),

    transforms.Resize((IMG_SIZE, IMG_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


# ==============================
# 4. LOAD BEST TRAINED MODEL
# ==============================

def load_best_model(model_path, device):

    if not os.path.exists(model_path):

        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Run 03_ablation_study.py first."
        )

    # Load checkpoint
    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions
        checkpoint = torch.load(
            model_path,
            map_location=device
        )

    # Read checkpoint information
    model_config = checkpoint["model_config"]

    arch = model_config["architecture"]

    class_names = checkpoint.get(
        "class_names",
        DEFAULT_CLASSES
    )

    num_classes = len(class_names)

    # Recreate the correct model architecture
    if arch == "batchnorm":

        model = BatchNormCNN(
            num_classes=num_classes
        )

    elif arch == "dropout":

        dropout_rate = model_config.get(
            "dropout_rate",
            0.3
        )

        model = DropoutCNN(
            num_classes=num_classes,
            dropout_rate=dropout_rate
        )

    elif arch == "deeper":

        model = DeeperCNN(
            num_classes=num_classes
        )

    elif arch == "baseline":

        model = BaselineCNN(
            num_classes=num_classes
        )

    else:

        raise ValueError(
            f"Unknown model architecture: {arch}"
        )

    # Load trained weights
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)

    model.eval()

    print("\nModel loaded successfully.")

    print("Architecture:", arch)
    print("Classes:", class_names)
    print("Device:", device)

    return model, class_names


# ==============================
# 5. REAL-TIME WEBCAM
# ==============================

def main():

    # Load the selected best model
    model, class_names = load_best_model(
        MODEL_PATH,
        device
    )

    # Load Haar Cascade face detector
    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_cascade = cv2.CascadeClassifier(
        cascade_path
    )

    if face_cascade.empty():

        raise RuntimeError(
            "Failed to load Haar Cascade face detector."
        )

    # Open laptop webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open webcam. "
            "Check camera permissions or webcam index."
        )

    print("\nWebcam started.")
    print("Press 'q' to exit.")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:

                print("Failed to capture webcam frame.")
                break

            # Mirror webcam image
            frame = cv2.flip(frame, 1)

            # Convert frame to grayscale
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=5,
                minSize=(48, 48)
            )

            # Process each detected face
            for (x, y, w, h) in faces:

                # Extract face region
                face_roi = gray[
                    y:y + h,
                    x:x + w
                ]

                # Convert to PIL image
                face_pil = Image.fromarray(
                    face_roi
                )

                # Preprocess face
                input_tensor = preprocess(
                    face_pil
                ).unsqueeze(0).to(device)

                # Predict facial expression
                with torch.no_grad():

                    outputs = model(input_tensor)

                    probabilities = F.softmax(
                        outputs,
                        dim=1
                    )

                    confidence, pred_idx = torch.max(
                        probabilities,
                        dim=1
                    )

                # Get predicted class
                label = class_names[
                    pred_idx.item()
                ].capitalize()

                confidence_percentage = (
                    confidence.item() * 100
                )

                display_text = (
                    f"{label} ({confidence_percentage:.1f}%)"
                )

                # Draw face bounding box
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (85, 93, 79),
                    2
                )

                # Display prediction above face
                text_y = (
                    y - 10 if y - 10 > 20
                    else y + h + 25
                )

                cv2.putText(
                    frame,
                    display_text,
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            # Display instructions
            cv2.putText(
                frame,
                "Press 'q' to exit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            # Display webcam window
            cv2.imshow(
                "Facial Expression Recognition",
                frame
            )

            # Exit when Q is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):

                break

    finally:

        # Release webcam and close windows
        cap.release()

        cv2.destroyAllWindows()

        print("\nWebcam closed.")


# ==============================
# 6. RUN PROGRAM
# ==============================

if __name__ == "__main__":

    main()