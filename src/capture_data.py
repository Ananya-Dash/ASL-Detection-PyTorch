import argparse
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def parse_args():
    parser = argparse.ArgumentParser(description="Capture webcam images for one ASL class.")
    parser.add_argument("--label", help="Class label to save images under, for example hello or A.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index. Default: 0.")
    return parser.parse_args()


def next_image_number(output_path: Path, label: str) -> int:
    existing_numbers = []
    for image_path in output_path.glob(f"{label}_*.jpg"):
        suffix = image_path.stem.replace(f"{label}_", "", 1)
        if suffix.isdigit():
            existing_numbers.append(int(suffix))
    return max(existing_numbers, default=-1) + 1


def main():
    args = parse_args()
    current_label = args.label or input("Enter label for the images (e.g., A, hello, thanks): ").strip()
    if not current_label:
        raise ValueError("Label cannot be empty.")

    output_path = DATA_DIR / current_label
    output_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    count = next_image_number(output_path, current_label)
    print("Starting webcam. Press 's' to save a frame and 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            cv2.putText(
                display,
                f"Label: {current_label} | Saved: {count} | s=save q=quit",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("ASL Data Capture", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                image_path = output_path / f"{current_label}_{count}.jpg"
                cv2.imwrite(str(image_path), frame)
                print(f"Saved {image_path}")
                count += 1
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
