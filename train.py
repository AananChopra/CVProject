import os
import glob
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Configuration
DATA_DIR = 'train'
MODEL_SAVE_PATH = 'model.pth'
HISTORY_SAVE_PATH = 'training_history.json'
BATCH_SIZE = 32
EPOCHS = 50
PATIENCE = 5
LEARNING_RATE = 1e-4

class DogsCatsDataset(Dataset):
    def __init__(self, file_paths, transform=None):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Label: 0 for cat, 1 for dog
        filename = os.path.basename(img_path)
        label = 1 if filename.startswith('dog') else 0
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data transformation
    # ResNet expects 224x224 images and specific normalization
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load all image paths
    all_files = glob.glob(os.path.join(DATA_DIR, '*.jpg'))
    if not all_files:
        print(f"Error: No images found in {DATA_DIR}. Please check the path.")
        return

    # Train/Validation split (80/20)
    train_files, val_files = train_test_split(all_files, test_size=0.2, random_state=42)
    print(f"Total images: {len(all_files)}. Training: {len(train_files)}, Validation: {len(val_files)}")

    # Datasets and DataLoaders
    train_dataset = DogsCatsDataset(train_files, transform=transform_train)
    val_dataset = DogsCatsDataset(val_files, transform=transform_val)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # Initialize Model (ResNet18 pre-trained)
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    
    # Replace final fully connected layer for binary classification
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 1) # Output 1 logit for binary classification
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training Loop
    best_val_loss = float('inf')
    best_val_acc = 0.0
    epochs_no_improve = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        running_loss = 0.0
        corrects = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for inputs, labels in pbar:
            inputs = inputs.to(device)
            labels = labels.to(device).float().unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            corrects += torch.sum(preds == labels.data)
            total += inputs.size(0)

            pbar.set_postfix({'loss': loss.item()})

        epoch_loss = running_loss / total
        epoch_acc = corrects.double() / total
        
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc.item())

        # Validation phase
        model.eval()
        val_running_loss = 0.0
        val_corrects = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                inputs = inputs.to(device)
                labels = labels.to(device).float().unsqueeze(1)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_corrects += torch.sum(preds == labels.data)
                val_total += inputs.size(0)

        val_epoch_loss = val_running_loss / val_total
        val_epoch_acc = val_corrects.double() / val_total
        
        history['val_loss'].append(val_epoch_loss)
        history['val_acc'].append(val_epoch_acc.item())

        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} | Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}")

        # Save best model based on validation loss
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            best_val_acc = val_epoch_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Saved best model with Val Loss: {best_val_loss:.4f} and Val Acc: {best_val_acc:.4f}")
        else:
            epochs_no_improve += 1
            print(f"Early stopping counter: {epochs_no_improve} out of {PATIENCE}")

        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping triggered. Training stopped after {epoch+1} epochs.")
            break

    # Save training history
    with open(HISTORY_SAVE_PATH, 'w') as f:
        json.dump(history, f)
    print("Training complete. History saved.")

if __name__ == '__main__':
    main()
