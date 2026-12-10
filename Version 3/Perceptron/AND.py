"""Train and display a single perceptron for the AND logic gate."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def step(value):
    # Step activation returns 1 for a non-negative input, else 0.
    return int(value >= 0)


def main():
    # Four input pairs and AND truth-table answers.
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 0, 0, 1])
    # Start weights and bias at zero.
    weights = np.zeros(2)
    bias = 0.0
    # Perceptron learning updates weights for 30 passes.
    for _ in range(30):
        for row, target in zip(x, y):
            # Weighted sum and bias produce the predicted class.
            pred = step(np.dot(row, weights) + bias)
            # Error compares the prediction with the truth table.
            error = target - pred
            # Perceptron rule updates weights and bias.
            weights += 0.1 * error * row
            bias += 0.1 * error
    # Print the learned AND output for every input pair.
    print("AND perceptron truth table")
    for row, target in zip(x, y):
        pred = step(np.dot(row, weights) + bias)
        print(f"{row.astype(int).tolist()} -> {pred} (expected {target})")

    # Plot the points and the perceptron's decision boundary.
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm", s=150, edgecolors="black")
    xx = np.linspace(-0.2, 1.2, 100)
    if abs(weights[1]) > 1e-9:
        ax.plot(xx, -(weights[0] * xx + bias) / weights[1], color="#202124", label="Decision boundary")
    ax.set(xlim=(-0.2, 1.2), ylim=(-0.2, 1.2), xticks=[0, 1], yticks=[0, 1],
           xlabel="Input A", ylabel="Input B", title="AND Perceptron")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    # Save the graph for the dashboard output panel.
    out = Path(os.environ.get("CRACK_OUTPUT_DIR", Path(__file__).parent / "runs"))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "decision_boundary.png", dpi=150)
    print(f"Graph saved: {out / 'decision_boundary.png'}")


if __name__ == "__main__":
    main()
