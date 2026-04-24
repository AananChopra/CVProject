# Dogs vs Cats Classifier

An end-to-end image classification project fine-tuning a ResNet18 model using PyTorch to distinguish between dogs and cats, featuring a modern web interface built with FastAPI and vanilla web technologies.

## Prerequisites

- **Python**: 3.8+
- **CUDA**: 12.1 (Optional but recommended for GPU acceleration)
- The raw dataset from Kaggle must be extracted such that the `train` directory is in the root of this project folder (`train/*.jpg`).

## 1. Installation

Install the required Python packages using `pip`. The command below assumes you are installing PyTorch for CUDA 12.1.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install fastapi uvicorn python-multipart pillow scikit-learn matplotlib seaborn tqdm
```

## 2. Training the Model

The training script automatically splits your dataset, applies dynamic image augmentations, and trains the ResNet18 model. It includes **Early Stopping** to prevent overfitting if the validation loss stagnates.

```bash
python train.py
```

- **Live Progress**: You will see a `tqdm` live progress bar displaying the batches, current loss, and validation metrics after every epoch.
- **Output**: Generates `model.pth` (the best model weights) and `training_history.json`.

## 3. Evaluating the Model

Once training finishes, you can generate visual metrics and check the model's accuracy on the validation split.

```bash
python evaluate.py
```

- **Output**: Prints Accuracy, Precision, Recall, and F1 Score to the console.
- **Visuals**: Saves `training_curves.png` (Loss & Accuracy over epochs) and `confusion_matrix.png` to the root directory.

## 4. Running the Web Application

To test the model interactively, run the FastAPI server which serves a beautiful frontend.

```bash
uvicorn app:app --reload
```

- Open your browser and go to: `http://localhost:8000`
- **Usage**: Drag and drop any image onto the page or click to upload. The UI will instantly display the prediction (Dog or Cat) and the model's confidence percentage.

## Architecture Documentation

For a deep dive into the network layers, preprocessing steps, and training loop logic, please refer to the `architecture_and_training.md` file.
