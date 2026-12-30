import csv
import os
import importlib
from datetime import datetime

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

WINDOW_TITLE = "OG Detector"
HEADER_HEIGHT = 56
FOOTER_HEIGHT = 70
WEBCAM_RESULTS_DIR = os.path.join("results", "04_realtime_webcam")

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


def draw_expression_icon(image, center, radius, emotion):

    x, y = center
    face_color = (35, 220, 255)
    feature_color = (45, 48, 55)

    cv2.circle(image, center, radius, face_color, -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, (245, 245, 245), 1, cv2.LINE_AA)

    eye_offset = max(3, radius // 3)
    eye_radius = max(1, radius // 10)
    eye_y = y - radius // 4
    cv2.circle(image, (x - eye_offset, eye_y), eye_radius, feature_color, -1)
    cv2.circle(image, (x + eye_offset, eye_y), eye_radius, feature_color, -1)

    mouth_center = (x, y + radius // 5)
    mouth_size = (max(3, radius // 2), max(2, radius // 3))

    if emotion == "happy":
        cv2.ellipse(
            image, mouth_center, mouth_size, 0, 0, 180,
            feature_color, max(1, radius // 10), cv2.LINE_AA
        )
    elif emotion == "sad":
        cv2.ellipse(
            image, mouth_center, mouth_size, 0, 180, 360,
            feature_color, max(1, radius // 10), cv2.LINE_AA
        )
    elif emotion in {"surprise", "fear"}:
        cv2.ellipse(
            image, mouth_center, (max(2, radius // 5), max(3, radius // 4)),
            0, 0, 360, feature_color, max(1, radius // 10), cv2.LINE_AA
        )
    elif emotion == "angry":
        cv2.line(
            image, (x - eye_offset - 2, eye_y - 3),
            (x - eye_offset + 2, eye_y), feature_color, 2, cv2.LINE_AA
        )
        cv2.line(
            image, (x + eye_offset - 2, eye_y),
            (x + eye_offset + 2, eye_y - 3), feature_color, 2, cv2.LINE_AA
        )
        cv2.line(
            image, (x - radius // 3, y + radius // 2),
            (x + radius // 3, y + radius // 2), feature_color, 2, cv2.LINE_AA
        )
    else:
        cv2.line(
            image, (x - radius // 3, y + radius // 3),
            (x + radius // 3, y + radius // 3), feature_color, 2, cv2.LINE_AA
        )


def save_capture(canvas, predictions):

    if not predictions:
        return None

    os.makedirs(WEBCAM_RESULTS_DIR, exist_ok=True)
    capture_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_name = f"webcam_capture_{capture_id}.png"
    image_path = os.path.join(WEBCAM_RESULTS_DIR, image_name)

    if not cv2.imwrite(image_path, canvas):
        raise OSError(f"Could not save webcam capture: {image_path}")

    capture_time = datetime.now()
    csv_path = os.path.join(WEBCAM_RESULTS_DIR, "predictions.csv")
    csv_exists = os.path.exists(csv_path)
    fieldnames = [
        "timestamp",
        "preview_file",
        "expression",
        "confidence_percent",
        "x",
        "y",
        "width",
        "height"
    ]

    with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

        if not csv_exists:
            writer.writeheader()

        for prediction in predictions:
            x, y, width, height = prediction["box"]
            writer.writerow({
                "timestamp": capture_time.isoformat(timespec="seconds"),
                "preview_file": image_name,
                "expression": prediction["label"],
                "confidence_percent": f"{prediction['confidence']:.2f}",
                "x": x,
                "y": y,
                "width": width,
                "height": height
            })

    return image_path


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

    ui_state = {
        "save_requested": False,
        "exit_requested": False,
        "buttons": {}
    }

    def handle_mouse(event, x, y, flags, callback_parameter):
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            return

        for button_name, bounds in ui_state["buttons"].items():
            left, top, right, bottom = bounds
            if left <= x <= right and top - 8 <= y <= bottom + 8:
                if button_name == "save":
                    ui_state["save_requested"] = True
                elif button_name == "exit":
                    ui_state["exit_requested"] = True
                return

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_TITLE, handle_mouse)
    status_message = ""

    print(f"\n{WINDOW_TITLE} started. Click Save or Exit.")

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
            frame_height, frame_width = frame.shape[:2]
            annotated = frame.copy()
            predictions = []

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
                predictions.append({
                    "label": label,
                    "confidence": confidence_percentage,
                    "box": (x, y, w, h),
                })

                # Draw a clean face outline and expression badge.
                cv2.rectangle(
                    annotated,
                    (x, y),
                    (x + w, y + h),
                    (145, 210, 145),
                    2
                )

                badge_text = f"{label} {confidence_percentage:.0f}%"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.62
                text_size, _ = cv2.getTextSize(
                    badge_text,
                    font,
                    font_scale,
                    2
                )
                badge_height = 38
                badge_width = text_size[0] + 56
                badge_x = min(
                    max(0, x),
                    max(0, frame_width - badge_width)
                )
                badge_y = min(
                    max(0, y + h - badge_height),
                    max(0, frame_height - badge_height)
                )

                cv2.rectangle(
                    annotated,
                    (badge_x, badge_y),
                    (badge_x + badge_width, badge_y + badge_height),
                    (35, 43, 51),
                    -1
                )
                cv2.rectangle(
                    annotated,
                    (badge_x, badge_y),
                    (badge_x + badge_width, badge_y + badge_height),
                    (145, 210, 145),
                    1
                )
                icon_radius = 13
                icon_center = (badge_x + 20, badge_y + badge_height // 2)
                draw_expression_icon(
                    annotated,
                    icon_center,
                    icon_radius,
                    class_names[pred_idx.item()].casefold()
                )
                cv2.putText(
                    annotated,
                    badge_text,
                    (badge_x + 40, badge_y + 25),
                    font,
                    font_scale,
                    (245, 245, 245),
                    2,
                    cv2.LINE_AA
                )

            # Build the title bar above the annotated live video.
            canvas = cv2.copyMakeBorder(
                annotated,
                HEADER_HEIGHT,
                FOOTER_HEIGHT,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(20, 25, 35)
            )
            cv2.rectangle(
                canvas,
                (0, 0),
                (frame_width, HEADER_HEIGHT),
                (30, 35, 47),
                -1
            )
            title_font = cv2.FONT_HERSHEY_SIMPLEX
            title_scale = 0.72
            title_size, _ = cv2.getTextSize(
                WINDOW_TITLE,
                title_font,
                title_scale,
                2
            )
            title_x = max(12, (frame_width - title_size[0]) // 2)
            cv2.putText(
                canvas,
                WINDOW_TITLE,
                (title_x, 37),
                title_font,
                title_scale,
                (235, 238, 244),
                2,
                cv2.LINE_AA
            )
            cv2.putText(
                canvas,
                "LIVE",
                (max(10, frame_width - 155), 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (170, 190, 205),
                1,
                cv2.LINE_AA
            )
            cv2.putText(
                canvas,
                "Visible expression only - not an emotional-state assessment",
                (12, HEADER_HEIGHT + frame_height + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (185, 195, 205),
                1,
                cv2.LINE_AA
            )

            if status_message:
                cv2.putText(
                    canvas,
                    status_message,
                    (12, HEADER_HEIGHT + frame_height + 54),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (150, 225, 160),
                    1,
                    cv2.LINE_AA
                )

            footer_top = HEADER_HEIGHT + frame_height
            button_top = footer_top + 31
            button_height = 30
            exit_right = frame_width - 12
            exit_left = exit_right - 76
            save_right = exit_left - 8
            save_left = save_right - 92
            ui_state["buttons"] = {
                "save": (
                    save_left,
                    button_top,
                    save_right,
                    button_top + button_height
                ),
                "exit": (
                    exit_left,
                    button_top,
                    exit_right,
                    button_top + button_height
                )
            }

            for button_name, bounds in ui_state["buttons"].items():
                left, top, right, bottom = bounds
                button_color = (
                    (73, 126, 76)
                    if button_name == "save"
                    else (75, 75, 105)
                )
                button_text = button_name.upper()
                cv2.rectangle(
                    canvas,
                    (left, top),
                    (right, bottom),
                    button_color,
                    -1
                )
                cv2.rectangle(
                    canvas,
                    (left, top),
                    (right, bottom),
                    (200, 210, 220),
                    1
                )
                text_size, _ = cv2.getTextSize(
                    button_text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    1
                )
                text_x = left + (right - left - text_size[0]) // 2
                text_y = top + (bottom - top + text_size[1]) // 2
                cv2.putText(
                    canvas,
                    button_text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

            # Display webcam window
            cv2.imshow(WINDOW_TITLE, canvas)

            cv2.waitKey(1)

            if ui_state["save_requested"]:
                ui_state["save_requested"] = False
                saved_path = save_capture(canvas, predictions)
                if saved_path is None:
                    status_message = "No face detected"
                    print(status_message)
                else:
                    status_message = "Capture saved"
                    print(f"Saved capture: {saved_path}")

            if ui_state["exit_requested"]:
                print("Exit button clicked.")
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