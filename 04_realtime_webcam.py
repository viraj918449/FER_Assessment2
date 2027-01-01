import os
import importlib
import urllib.request
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# Import only BaselineCNN at startup (avoids AttributeError if ablation class names differ)
baseline_mod = importlib.import_module("02_baseline_cnn")
BaselineCNN = baseline_mod.BaselineCNN

# ---------------------------------------------------------
# 1. Configuration & Device Setup
# ---------------------------------------------------------
MODEL_PATH = os.path.join("models", "best_fer_model.pth")
LOCAL_CASCADE_PATH = "haarcascade_frontalface_default.xml"
CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "data/haarcascades/haarcascade_frontalface_default.xml"
)

IMG_SIZE = 48
DEFAULT_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Exact same preprocessing used during training/validation
preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ---------------------------------------------------------
# 2. Load Haar Cascade Safely (with Auto-Download Fallback)
# ---------------------------------------------------------
def load_face_cascade():
    # 1. Check OpenCV's built-in path first
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        builtin_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(builtin_path):
            cascade = cv2.CascadeClassifier(builtin_path)
            if not cascade.empty():
                return cascade

    # 2. Check local project folder, or download if missing
    if not os.path.exists(LOCAL_CASCADE_PATH):
        print("Downloading haarcascade_frontalface_default.xml...")
        urllib.request.urlretrieve(CASCADE_URL, LOCAL_CASCADE_PATH)
        print(f"Saved Haar Cascade to: {LOCAL_CASCADE_PATH}")

    cascade = cv2.CascadeClassifier(LOCAL_CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError(
            "Failed to load Haar Cascade face detector. "
            "Check your internet connection or download the XML manually."
        )
    return cascade


# ---------------------------------------------------------
# 3. Load Winning Model Safely
# ---------------------------------------------------------
def load_best_model(model_path, device):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. Run 03_ablation_study.py first."
        )

    checkpoint = torch.load(model_path, map_location=device)
    arch = checkpoint.get("arch", "baseline") if isinstance(checkpoint, dict) else "baseline"
    class_names = checkpoint.get("classes", DEFAULT_CLASSES) if isinstance(checkpoint, dict) else DEFAULT_CLASSES
    num_classes = len(class_names)

    if arch == "regularised":
        ablation_mod = importlib.import_module("03_ablation_study")
        model = ablation_mod.RegularisedCNN(num_classes=num_classes)
    elif arch == "deeper":
        ablation_mod = importlib.import_module("03_ablation_study")
        model = ablation_mod.DeeperCNN(num_classes=num_classes)
    else:
        model = BaselineCNN(num_classes=num_classes)

    # Handle different checkpoint formats safely
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"Loaded model architecture: '{arch}' | Classes: {class_names} | Device: {device}")
    return model, class_names


# ---------------------------------------------------------
# 4. Real-Time Webcam Inference Loop
# ---------------------------------------------------------
def main():
    model, class_names = load_best_model(MODEL_PATH, device)
    face_cascade = load_face_cascade()

    # Open default laptop webcam (index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions or index.")

    print("Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            break

        # Mirror the frame for a more natural live preview
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(48, 48),
        )

        for (x, y, w, h) in faces:
            # Crop and preprocess the detected face region
            face_roi = gray[y:y + h, x:x + w]
            face_pil = Image.fromarray(face_roi)
            input_tensor = preprocess(face_pil).unsqueeze(0).to(device)

            # Predict expression
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, pred_idx = torch.max(probabilities, dim=1)

            label = class_names[pred_idx.item()].capitalize()
            conf_pct = confidence.item() * 100.0
            display_text = f"{label} ({conf_pct:.1f}%)"

            # Draw bounding box and label on the frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (85, 93, 79), 2)
            text_y = y - 10 if y - 10 > 20 else y + h + 25
            cv2.putText(
                frame,
                display_text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            "Press 'q' to exit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("PUSL3123 - Real-Time Facial Expression Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed cleanly.")


if __name__ == "__main__":
    main()