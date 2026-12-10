"""Run the dataset-based ANN/MLP crack classifier with ReLU hidden layers."""
import sys
from pathlib import Path

# Add Version 4 to the import path to find the shared ANN code.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Use the common dataset and training steps for this ANN example.
from _vision_runner import run_model


if __name__ == "__main__":
    # Start binary crack classification with the ANN model.
    run_model("ann")


