"""Train the EfficientNet-B0 crack classifier."""
import sys
from pathlib import Path

# Add Version 4 so Python can find the shared CNN training code.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Import the shared dataset and training steps.
from _vision_runner import run_model


if __name__ == "__main__":
    # Train the EfficientNet-B0 model on the crack dataset.
    run_model("efficientnet")

