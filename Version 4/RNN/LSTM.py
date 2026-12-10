from pathlib import Path
import sys

# Use Version 4's shared image and training code.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _vision_runner import run_model

if __name__ == "__main__":
    run_model("lstm")
