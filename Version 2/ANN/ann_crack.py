"""Run the dataset-based ANN/MLP version with step activation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _vision_runner import run_model


if __name__ == "__main__":
    run_model("ann")
