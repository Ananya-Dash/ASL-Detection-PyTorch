
# ASL Detection Project

This project detects American Sign Language (ASL) signs using webcam input. It lets you capture hand-sign images, preprocess them with MediaPipe, train a PyTorch ResNet18 image classifier, and run real-time webcam detection.

## Tech Stack

- Python
- OpenCV
- MediaPipe
- PyTorch
- Torchvision ResNet18 transfer learning
- VS Code

## Project Structure

```text
ASL-Detection/
  .vscode/
    launch.json
    settings.json
    tasks.json
  data/                 # Raw captured images by label
  processed_data/       # Cropped hand images by label
  models/               # Trained model and class names
  src/
    capture_data.py
    preprocess_data.py
    train_model.py
    real_time_detection.py
  requirements.txt
```

## Setup in VS Code

Open this folder in VS Code, then run these commands in the VS Code terminal:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Select `.venv` as the Python interpreter when VS Code asks.

> PyTorch works well on Python 3.10. The first training run may download pretrained ResNet18 weights.

## How to Run

### 1. Capture ASL Images

```powershell
python src\capture_data.py --label hello
```

Press `s` to save frames and `q` to quit. Repeat for each class, for example:

```powershell
python src\capture_data.py --label thanks
python src\capture_data.py --label yes
python src\capture_data.py --label goodbye
```

Images are saved under `data/<label>/`.

### 2. Preprocess Data

```powershell
python src\preprocess_data.py
```

This detects the hand with MediaPipe, crops it, resizes it to `224x224`, and saves it under `processed_data/<label>/`.

### 3. Train the Model

```powershell
python src\train_model.py
```

Training saves:

- `models/asl_resnet18.pth`
- `models/class_names.json`

### 4. Run Real-Time Detection

```powershell
python src\real_time_detection.py
```

Press `q` to quit the webcam window.

## VS Code Shortcuts

The `.vscode` folder includes launch configurations for:

- Capture Data
- Preprocess Data
- Train Model
- Real-Time Detection

Open the Run and Debug panel in VS Code and choose the task you want.

## Tips for Better Results

- Capture many samples for every sign.
- Use different hand positions, distances, lighting, and speeds.
- Keep the background simple when collecting data.
- Add more samples for classes that the model confuses.
- Re-run preprocessing and training whenever you add more data.
