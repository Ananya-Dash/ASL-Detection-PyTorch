from pathlib import Path

import cv2
import mediapipe as mp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "processed_data"
IMAGE_SIZE = (224, 224)
MARGIN = 20


def crop_hand(image, hand_landmarks):
    h, w, _ = image.shape
    x_values = [landmark.x for landmark in hand_landmarks.landmark]
    y_values = [landmark.y for landmark in hand_landmarks.landmark]

    x_min = max(0, int(min(x_values) * w - MARGIN))
    y_min = max(0, int(min(y_values) * h - MARGIN))
    x_max = min(w, int(max(x_values) * w + MARGIN))
    y_max = min(h, int(max(y_values) * h + MARGIN))

    if x_max <= x_min or y_max <= y_min:
        return None

    return image[y_min:y_max, x_min:x_max]


def main():
    if not INPUT_DIR.exists():
        raise RuntimeError(f"Input directory not found: {INPUT_DIR}. Run capture_data.py first.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

    try:
        for label_path in sorted(path for path in INPUT_DIR.iterdir() if path.is_dir()):
            output_path = OUTPUT_DIR / label_path.name
            output_path.mkdir(parents=True, exist_ok=True)

            for image_path in sorted(label_path.glob("*")):
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue

                image = cv2.imread(str(image_path))
                if image is None:
                    print(f"Could not read {image_path}, skipping...")
                    continue

                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = hands.process(image_rgb)

                if not result.multi_hand_landmarks:
                    print(f"No hand detected in {image_path.name}, skipping...")
                    continue

                hand_image = crop_hand(image, result.multi_hand_landmarks[0])
                if hand_image is None:
                    print(f"Invalid hand crop in {image_path.name}, skipping...")
                    continue

                hand_image_resized = cv2.resize(hand_image, IMAGE_SIZE)
                output_file = output_path / image_path.name
                cv2.imwrite(str(output_file), hand_image_resized)
                print(f"Processed and saved: {output_file}")
    finally:
        hands.close()


if __name__ == "__main__":
    main()
