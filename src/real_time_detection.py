import json
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "asl_resnet18.pth"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.6


def load_labels():
    if CLASS_NAMES_PATH.exists():
        return json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    return ["goodbye", "hello", "I_Love_You", "thanks", "where", "yes"]


def build_model(num_classes):
    model = resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )
    return model


def build_inference_transform():
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def speak_text(text):
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        print(f"Text-to-speech skipped: {exc}")


def async_generate_voice(text):
    threading.Thread(target=speak_text, args=(text,), daemon=True).start()


def main():
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}. Run train_model.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    labels = checkpoint.get("class_names", load_labels())

    model = build_model(num_classes=len(labels))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    inference_transform = build_inference_transform()

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera index 0.")

    print("Starting webcam... Press 'q' to quit.")
    last_prediction = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(frame_rgb)

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    h, w, _ = frame.shape
                    x_min = int(min([landmark.x for landmark in hand_landmarks.landmark]) * w)
                    y_min = int(min([landmark.y for landmark in hand_landmarks.landmark]) * h)
                    x_max = int(max([landmark.x for landmark in hand_landmarks.landmark]) * w)
                    y_max = int(max([landmark.y for landmark in hand_landmarks.landmark]) * h)

                    margin = 20
                    x_min = max(0, x_min - margin)
                    y_min = max(0, y_min - margin)
                    x_max = min(w, x_max + margin)
                    y_max = min(h, y_max + margin)

                    hand_image = frame[y_min:y_max, x_min:x_max]
                    if hand_image.size == 0:
                        continue

                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
                    hand_image_rgb = cv2.cvtColor(hand_image, cv2.COLOR_BGR2RGB)
                    input_tensor = inference_transform(hand_image_rgb).unsqueeze(0).to(device)

                    with torch.no_grad():
                        logits = model(input_tensor)
                        probabilities = torch.softmax(logits, dim=1)[0]

                    predicted_label_index = int(torch.argmax(probabilities).item())
                    predicted_label = labels[predicted_label_index]
                    display_label = predicted_label.replace("_", " ")
                    probability = float(probabilities[predicted_label_index].item())

                    if probability < CONFIDENCE_THRESHOLD:
                        display_label = "uncertain"

                    if display_label != "uncertain" and predicted_label != last_prediction:
                        async_generate_voice(display_label)
                        last_prediction = predicted_label

                    cv2.putText(
                        frame,
                        f"Prediction: {display_label}",
                        (x_min, max(30, y_min - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Confidence: {probability * 100:.2f}%",
                        (x_min, max(60, y_min - 40)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            cv2.imshow("ASL Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()


if __name__ == "__main__":
    main()
