"""Train and display a single perceptron for the AND logic gate."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1),
]


def predict(x, weights, bias):
    """Apply the perceptron step activation to one input pair."""
    total = weights[0] * x[0] + weights[1] * x[1] + bias
    return 1 if total >= 0 else 0


def train(data, learning_rate=1.0, max_epochs=20):
    """Learn weights and bias using the class perceptron update rule."""
    weights = [0.0, 0.0]
    bias = 0.0

    for epoch in range(1, max_epochs + 1):
        mistakes = 0
        for inputs, target in data:
            output = predict(inputs, weights, bias)
            error = target - output
            if error != 0:
                weights[0] += learning_rate * error * inputs[0]
                weights[1] += learning_rate * error * inputs[1]
                bias += learning_rate * error
                mistakes += 1

        print(f"Epoch {epoch}: mistakes={mistakes}, weights={weights}, bias={bias}")
        if mistakes == 0:
            break

    return weights, bias


def test(data, weights, bias):
    """Print the target and learned output for every logic-gate input."""
    print("\nA  B  | target | prediction")
    for inputs, target in data:
        output = predict(inputs, weights, bias)
        print(f"{inputs[0]}  {inputs[1]}  |   {target}    |     {output}")


def plot_boundary(data, weights, bias):
    """Save the decision boundary for the project dashboard."""
    x = np.array([row for row, _ in data], dtype=float)
    y = np.array([target for _, target in data])
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm", s=150, edgecolors="black")
    xx = np.linspace(-0.2, 1.2, 100)
    if abs(weights[1]) > 1e-9:
        yy = -(weights[0] * xx + bias) / weights[1]
        axis.plot(xx, yy, color="#202124", label="Decision boundary")
    axis.set(xlim=(-0.2, 1.2), ylim=(-0.2, 1.2), xticks=[0, 1], yticks=[0, 1],
             xlabel="Input A", ylabel="Input B", title="AND Perceptron")
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    fig.tight_layout()
    output_dir = Path(os.environ.get("CRACK_OUTPUT_DIR", Path(__file__).parent / "runs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "decision_boundary.png", dpi=150)
    plt.close(fig)
    print("Graph saved:", output_dir / "decision_boundary.png")


def main():
    weights, bias = train(DATA)
    print(f"\nLearned weights: w1={weights[0]}, w2={weights[1]}, bias={bias}")
    test(DATA, weights, bias)
    plot_boundary(DATA, weights, bias)


if __name__ == "__main__":
    main()
