"""Shared image-classification training used by the ANN, CNN, and RNN model files."""
# This file keeps the common dataset and training steps in one place.
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
# ANN uses small images so the basic MLP can train faster.
IMAGE_SIZE = 32


class CrackImages(Dataset):
    # Store image paths, labels, and image preprocessing steps.
    def __init__(self, files, labels, transform):
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self):
        # Tell PyTorch how many images are in this dataset.
        return len(self.files)

    def __getitem__(self, index):
        # Open one image, convert it to RGB, and return its label.
        with Image.open(self.files[index]) as image:
            image = image.convert("RGB")
        return self.transform(image), int(self.labels[index])


class RecurrentCrackClassifier(nn.Module):
    # Read each image row as one step in a short sequence.
    def __init__(self, kind):
        super().__init__()
        recurrent_layer = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.recurrent = recurrent_layer(
            input_size=IMAGE_SIZE * 3, hidden_size=32, batch_first=True
        )
        self.output_layer = nn.Sequential(nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, images):
        # Convert image shape (batch, channels, height, width) to a row sequence.
        sequence = images.permute(0, 2, 3, 1).reshape(images.size(0), IMAGE_SIZE, IMAGE_SIZE * 3)
        outputs, _state = self.recurrent(sequence)
        return self.output_layer(outputs[:, -1, :])


def build_model(kind, pretrained):
    # Choose the syllabus model named by the selected program.
    if kind in {"rnn", "lstm", "gru"}:
        return RecurrentCrackClassifier(kind)
    if kind == "ann":
        # ANN/MLP: flatten pixels, use ReLU in hidden layers, and Sigmoid output.
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * IMAGE_SIZE * IMAGE_SIZE, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid(),
        )
    if kind == "resnet":
        # ResNet-18 final layer gives one crack probability.
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Sequential(nn.Linear(model.fc.in_features, 1), nn.Sigmoid())
        return model
    if kind == "efficientnet":
        # Replace EfficientNet-B0's final layer for two-class prediction.
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        model.classifier[-1] = nn.Sequential(
            nn.Linear(model.classifier[-1].in_features, 1), nn.Sigmoid()
        )
        return model
    if kind == "convnext":
        # Replace ConvNeXt-Tiny's final layer for two-class prediction.
        model = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        )
        model.classifier[-1] = nn.Sequential(
            nn.Linear(model.classifier[-1].in_features, 1), nn.Sigmoid()
        )
        return model
    raise ValueError(f"Unknown model: {kind}")


def _image_folders(data_dir):
    # Dataset root must contain separate Negative and Positive folders.
    folders = {p.name.lower(): p for p in data_dir.iterdir() if p.is_dir()}
    if "negative" not in folders or "positive" not in folders:
        raise FileNotFoundError(
            f"Dataset folder must directly contain Negative/ and Positive/: {data_dir}"
        )
    return folders["negative"], folders["positive"]


def _save_data_overview(class_counts, samples, out_dir):
    # Save one graph for class counts.
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(["No crack", "Crack"], [class_counts["Negative"], class_counts["Positive"]],
           color=["#4c8bf5", "#f28b82"])
    ax.set(title="Dataset class counts", ylabel="Images")
    fig.tight_layout()
    fig.savefig(out_dir / "dataset_counts.png", dpi=150)
    plt.close(fig)

    # Pick a few examples from both classes for the image grid.
    choices = []
    rng = random.Random(31)
    for label, name in [(0, "No crack"), (1, "Crack")]:
        options = [sample for sample in samples if sample[1] == label]
        selected = rng.sample(options, min(4, len(options)))
        choices.extend((sample[0], name) for sample in selected)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, (path, name) in zip(axes.flatten(), choices):
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(name)
        ax.axis("off")
    for ax in axes.flatten()[len(choices):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "sample_images.png", dpi=150)
    plt.close(fig)


def _run_epoch(model, loader, loss_fn, device, optimizer=None):
    # An optimizer means this is a training pass; otherwise evaluate only.
    training = optimizer is not None
    model.train(training)
    total_loss, actual, predicted = 0.0, [], []
    for images, labels in loader:
        # Send image pixels and correct labels to CPU or GPU.
        images = images.to(device)
        targets = labels.float().view(-1, 1).to(device)
        if training:
            # Clear old gradients before calculating this batch's gradients.
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            # Forward pass produces a probability; loss compares it with target.
            outputs = model(images)
            loss = loss_fn(outputs, targets)
            if training:
                # Backpropagation calculates gradients; Adam updates weights.
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(labels)
        actual.extend(labels.tolist())
        # Probability 0.5 separates the Negative and Positive classes.
        batch_predictions = outputs.detach().view(-1).cpu() >= 0.5
        predicted.extend(batch_predictions.int().tolist())
    return total_loss / len(loader.dataset), np.asarray(actual), np.asarray(predicted)


def run_model(kind):
    # Get dataset and output folders from the dashboard settings.
    data_dir_text = os.environ.get("CRACK_DATA_DIR", "").strip()
    if data_dir_text:
        data_dir = Path(data_dir_text)
    else:
        # Direct PyCharm runs use the project's usual extracted-data folder.
        candidates = [ROOT / "Data" / "raw", ROOT / "data" / "raw", ROOT / "Data", ROOT / "data"]
        data_dir = next((path for path in candidates if path.is_dir() and
                         {p.name.lower() for p in path.iterdir() if p.is_dir()} >= {"negative", "positive"}), None)
        if data_dir is None:
            raise SystemExit("Dataset not found. Put Negative/ and Positive/ inside the project's Data/raw folder, or run from the dashboard.")
    if not data_dir.is_dir():
        raise SystemExit(f"Dataset folder not found: {data_dir}")
    try:
        _image_folders(data_dir)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    # Direct runs save results in the version's runs folder; dashboard supplies its own output folder.
    out_dir = Path(os.environ.get("CRACK_OUTPUT_DIR", ROOT / "runs" / kind))
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("CRACK_SEED", "42"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Locate image files in the two class folders.
    negative_dir, positive_dir = _image_folders(data_dir)
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    all_samples, counts = [], {}
    limit = int(os.environ.get("CRACK_MAX_PER_CLASS", "1000"))
    # At least 20 images per class are needed for stratified train/validation/test sets.
    if 0 < limit < 20:
        raise SystemExit("Use at least 20 images per class, or set the limit to 0 for all images.")
    sampler = random.Random(seed)
    # Read each class; the limit keeps classroom runs shorter.
    for label, name, folder in [(0, "Negative", negative_dir), (1, "Positive", positive_dir)]:
        images = sorted(path for path in folder.rglob("*") if path.suffix.lower() in extensions)
        counts[name] = len(images)
        if not images:
            raise SystemExit(f"No images found in {folder}")
        if limit > 0 and len(images) > limit:
            images = sorted(sampler.sample(images, limit))
        all_samples.extend((path, label) for path in images)
    # Show basic dataset exploration before model training.
    _save_data_overview(counts, all_samples, out_dir)
    # Split images into training, validation, and test sets.
    labels = np.asarray([label for _, label in all_samples])
    ids = np.arange(len(labels))
    train_ids, remaining = train_test_split(ids, test_size=0.2, random_state=seed, stratify=labels)
    val_ids, test_ids = train_test_split(
        remaining, test_size=0.5, random_state=seed, stratify=labels[remaining]
    )

    # Resize images to fit the selected model.
    image_size = IMAGE_SIZE if kind in {"ann", "rnn", "lstm", "gru"} else 128
    # ImageNet normalization and random flip are simple preprocessing/augmentation.
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(), normalize,
    ])
    # Training images use augmentation; evaluation images do not.
    train_data = CrackImages(
        [all_samples[i][0] for i in train_ids], labels[train_ids], train_transform
    )
    eval_data = CrackImages([s[0] for s in all_samples], labels, eval_transform)
    batch_size = int(os.environ.get("CRACK_BATCH_SIZE", "32"))
    # Use GPU when available; otherwise train on CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(eval_data, val_ids), batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        Subset(eval_data, test_ids), batch_size=batch_size, shuffle=False, num_workers=0
    )

    # Pretrained weights are optional for the CNN architectures.
    pretrained = os.environ.get("CRACK_PRETRAINED", "0") == "1" and kind in {
        "resnet", "efficientnet", "convnext"
    }
    model = build_model(kind, pretrained).to(device)
    # Binary cross-entropy measures crack/no-crack prediction error.
    loss_fn = nn.BCELoss()
    # Adam adjusts model weights using backpropagation gradients.
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(os.environ.get("CRACK_LEARNING_RATE", "0.0005"))
    )
    epochs = int(os.environ.get("CRACK_EPOCHS", "5"))
    best_val_loss = float("inf")
    best_state = None
    train_history, val_history = [], []
    print(f"Model: {kind} | images: {len(all_samples)} | device: {device} | pretrained: {pretrained}")
    print(f"Full dataset class counts: {counts}")
    print(f"Split sizes: train={len(train_ids)}, validation={len(val_ids)}, test={len(test_ids)}")
    # Repeat forward pass, loss calculation, backpropagation, and validation.
    for epoch in range(epochs):
        train_loss, train_y, train_pred = _run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )
        val_loss, val_y, val_pred = _run_epoch(model, val_loader, loss_fn, device)
        train_history.append(train_loss)
        val_history.append(val_loss)
        print(
            f"Epoch {epoch + 1}/{epochs} | train loss {train_loss:.4f}, "
            f"accuracy {accuracy_score(train_y, train_pred):.4f} | "
            f"validation loss {val_loss:.4f}, accuracy {accuracy_score(val_y, val_pred):.4f}"
        )
        # Keep weights from the epoch with the lowest validation loss.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    # Test the saved best model on images kept out of training.
    test_loss, actual, predicted = _run_epoch(model, test_loader, loss_fn, device)
    report = classification_report(
        actual, predicted, target_names=["No crack", "Crack"], output_dict=True, zero_division=0
    )
    # Save accuracy, class report, and confusion matrix for evaluation.
    metrics = {
        "model": kind, "pretrained": pretrained, "image_size": image_size,
        "images_used": len(all_samples),
        "split_counts": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "test_loss": test_loss, "test_accuracy": accuracy_score(actual, predicted),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(actual, predicted).tolist(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save({"model_state": model.state_dict(), **metrics}, out_dir / "best_model.pt")

    # Plot training and validation loss for each epoch.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, epochs + 1), train_history, marker="o", label="Train")
    ax.plot(range(1, epochs + 1), val_history, marker="o", label="Validation")
    ax.set(title=f"{kind} loss by epoch", xlabel="Epoch", ylabel="Binary cross entropy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_loss.png", dpi=150)
    plt.close(fig)
    # Plot confusion matrix to compare actual and predicted classes.
    cm = confusion_matrix(actual, predicted)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No crack", "Crack"],
           yticklabels=["No crack", "Crack"], xlabel="Predicted", ylabel="Actual",
           title="Test confusion matrix")
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("\nTest classification report:")
    print(classification_report(actual, predicted, target_names=["No crack", "Crack"], zero_division=0))
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"RESULT_DIR={out_dir}")

