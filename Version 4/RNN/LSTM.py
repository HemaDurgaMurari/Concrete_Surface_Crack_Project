"""Train LSTM to classify concrete images as Negative or Positive."""
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[2]
IMAGE_SIZE = 32
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 5

class CrackLSTM(nn.Module):
    """Read image rows using the LSTM hidden and cell states."""
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=IMAGE_SIZE * 3, hidden_size=16, batch_first=True)
        self.fc = nn.Linear(16, 2)

    def forward(self, images):
        # Treat each image row as one step in the sequence.
        sequence = images.permute(0, 2, 3, 1).reshape(images.size(0), IMAGE_SIZE, IMAGE_SIZE * 3)
        outputs, (hidden, cell) = self.lstm(sequence)
        return self.fc(outputs[:, -1, :])


def build_model():
    return CrackLSTM()

def dataset_folder():
    """Find the folder that directly contains Negative/ and Positive/."""
    text = os.environ.get("CRACK_DATA_DIR", "").strip().strip('"')
    if text:
        data_dir = Path(text)
    else:
        data_dir = ROOT / "Data" / "raw"
        if not (data_dir / "Negative").is_dir() or not (data_dir / "Positive").is_dir():
            text = input("Dataset folder containing Negative and Positive: ").strip().strip('"')
            data_dir = Path(text)

    if not data_dir.is_dir():
        raise SystemExit(f"Dataset folder not found: {data_dir}")
    if not (data_dir / "Negative").is_dir() or not (data_dir / "Positive").is_dir():
        raise SystemExit("Choose the folder that directly contains Negative/ and Positive/.")
    return data_dir


def load_data():
    """Resize images, split both classes and create data batches."""
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.ImageFolder(dataset_folder(), transform=transform)

    # ImageFolder sorts folder names, so Negative is 0 and Positive is 1.
    if [name.lower() for name in dataset.classes] != ["negative", "positive"]:
        raise SystemExit("Dataset must contain only the Negative/ and Positive/ classes.")

    # Use a small, balanced part of each class for a quick classroom run.
    max_per_class = int(os.environ.get("CRACK_MAX_PER_CLASS", "1000"))
    random.seed(42)
    train_indices, test_indices = [], []
    for class_id in range(2):
        class_indices = [i for i, label in enumerate(dataset.targets) if label == class_id]
        random.shuffle(class_indices)
        if max_per_class > 0:
            class_indices = class_indices[:max_per_class]
        if len(class_indices) < 5:
            raise SystemExit("Use at least 5 images in each class for train/test splitting.")
        split_at = int(len(class_indices) * 0.8)
        train_indices.extend(class_indices[:split_at])
        test_indices.extend(class_indices[split_at:])

    batch_size = max(2, int(os.environ.get("CRACK_BATCH_SIZE", str(BATCH_SIZE))))
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices), batch_size=batch_size, shuffle=False
    )
    print("Classes:", dataset.classes)
    print("Training images:", len(train_indices))
    print("Testing images:", len(test_indices))
    return train_loader, test_loader, dataset.classes


def train(model, train_loader, device):
    """Train with the forward, loss, backward and optimizer steps from class."""
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses, accuracies = [], []
    epochs = int(os.environ.get("CRACK_EPOCHS", str(EPOCHS)))

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)              # Forward pass
            loss = loss_function(outputs, labels) # Compare scores with labels
            optimizer.zero_grad()                 # Clear old gradients
            loss.backward()                       # Calculate gradients
            optimizer.step()                      # Update model weights

            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

        epoch_loss = total_loss / total
        epoch_accuracy = correct / total
        losses.append(epoch_loss)
        accuracies.append(epoch_accuracy)
        print(f"Epoch {epoch}/{epochs}: loss={epoch_loss:.4f}, accuracy={epoch_accuracy:.4f}")

    return losses, accuracies


def evaluate(model, test_loader, classes, device):
    """Measure predictions without calculating gradients."""
    model.eval()
    predictions, actual = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            predictions.extend(outputs.argmax(1).cpu().tolist())
            actual.extend(labels.tolist())

    print("\nTest accuracy:", f"{accuracy_score(actual, predictions):.4f}")
    print(classification_report(actual, predictions, labels=[0, 1],
                                target_names=classes, zero_division=0))
    return predictions, actual


def plot_training(losses, accuracies, output_dir):
    """Plot the loss and accuracy recorded at each epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(losses, marker="o")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(accuracies, marker="o", color="green")
    axes[1].set(title="Training accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curve.png", dpi=150)
    plt.close(fig)


def plot_confusion(actual, predictions, classes, output_dir):
    """Save a confusion matrix for the dashboard."""
    matrix = confusion_matrix(actual, predictions, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(4.5, 4))
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=classes,
             yticklabels=classes, xlabel="Predicted", ylabel="Actual",
             title="Confusion matrix")
    for (row, col), value in np.ndenumerate(matrix):
        axis.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    torch.manual_seed(42)
    random.seed(42)
    output_dir = Path(os.environ.get("CRACK_OUTPUT_DIR", ROOT / "runs" / "lstm"))
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, classes = load_data()
    model = build_model()
    print("Model ready:", type(model).__name__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    losses, accuracies = train(model, train_loader, device)
    predictions, actual = evaluate(model, test_loader, classes, device)
    plot_training(losses, accuracies, output_dir)
    plot_confusion(actual, predictions, classes, output_dir)
    torch.save(model.state_dict(), output_dir / "lstm.pth")
    print("Saved plots and model in:", output_dir)


if __name__ == "__main__":
    main()
