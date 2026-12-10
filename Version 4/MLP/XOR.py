"""Train an MLP on XOR and save its loss curve."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


class XORNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # MLP: two inputs, four hidden neurons, and one output neuron.
        self.network = nn.Sequential(
            nn.Linear(2, 4),
            # Sigmoid is the activation function used in this XOR example.
            nn.Sigmoid(),
            nn.Linear(4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.network(x)


def main():
    # Fix the random start so repeated runs are comparable.
    torch.manual_seed(7)
    # XOR truth table is the small training dataset.
    x_data = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y_data = torch.tensor([[0.], [1.], [1.], [0.]])
    model = XORNetwork()
    # Binary cross-entropy measures prediction error.
    loss_function = nn.BCELoss()
    # Adam updates the MLP weights during backpropagation.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    losses = []
    epochs = int(os.environ.get("CRACK_EPOCHS", "3000"))
    # Forward pass, loss, backpropagation, and weight update repeat each epoch.
    for epoch in range(epochs):
        predictions = model(x_data)
        loss = loss_function(predictions, y_data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if (epoch + 1) % 1000 == 0:
            print(f"Epoch {epoch + 1}, loss={loss.item():.4f}")
    # Print the final predictions without changing model weights.
    print("\nXOR predictions")
    model.eval()
    with torch.no_grad():
        predictions = model(x_data)
        for inputs, prediction, target in zip(x_data, predictions, y_data):
            output = int(prediction.item() >= 0.5)
            print(f"{inputs.int().tolist()} -> {output} (target: {int(target.item())}, p={prediction.item():.3f})")
    # Plot loss to show how training changes the error.
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(losses, color="#7667e8")
    ax.set(title="XOR MLP training loss", xlabel="Epoch", ylabel="Binary cross-entropy loss")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    # Save the loss graph for the dashboard.
    out = Path(os.environ.get("CRACK_OUTPUT_DIR", Path(__file__).parent / "runs"))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training_loss.png", dpi=150)
    print(f"Graph saved: {out / 'training_loss.png'}")


if __name__ == "__main__":
    main()
