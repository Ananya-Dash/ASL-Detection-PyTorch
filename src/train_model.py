import json
from pathlib import Path

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "processed_data"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "asl_resnet18.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2


def validate_dataset():
    if not INPUT_DIR.exists():
        raise RuntimeError(f"Processed data folder not found: {INPUT_DIR}. Run preprocess_data.py first.")

    class_dirs = [path for path in INPUT_DIR.iterdir() if path.is_dir()]
    if len(class_dirs) < 2:
        raise RuntimeError("Training needs at least two class folders inside processed_data.")


def build_transforms():
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_model(num_classes):
    try:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
    except Exception as exc:
        print(f"Could not load pretrained ResNet18 weights, using random initialization: {exc}")
        model = resnet18(weights=None)

    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )
    return model


def accuracy_from_logits(logits, labels):
    predictions = torch.argmax(logits, dim=1)
    return (predictions == labels).float().mean().item()


def run_epoch(model, dataloader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    total_accuracy = 0.0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        total_accuracy += accuracy_from_logits(logits, labels)

    batches = max(1, len(dataloader))
    return total_loss / batches, total_accuracy / batches


def main():
    validate_dataset()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dataset = datasets.ImageFolder(INPUT_DIR, transform=build_transforms())
    class_names = dataset.classes
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    validation_size = max(1, int(len(dataset) * VALIDATION_SPLIT))
    training_size = len(dataset) - validation_size
    if training_size < 1:
        raise RuntimeError("Not enough processed images to train. Add more samples first.")

    generator = torch.Generator().manual_seed(123)
    train_data, val_data = random_split(dataset, [training_size, validation_size], generator=generator)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    best_accuracy = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss: {train_loss:.4f}, train acc: {train_accuracy:.4f} | "
            f"val loss: {val_loss:.4f}, val acc: {val_accuracy:.4f}"
        )

        if val_accuracy >= best_accuracy:
            best_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": IMAGE_SIZE,
                },
                MODEL_PATH,
            )

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved class names to {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    main()
