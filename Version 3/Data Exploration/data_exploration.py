"""Create dataset class-count and sample-image plots for the dashboard."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    # Read the dataset location entered on the dashboard.
    data_dir = Path(os.environ.get("CRACK_DATA_DIR", ""))
    if not data_dir.is_dir():
        raise SystemExit("Choose the extracted dataset folder in the dashboard.")
    # Find the two class folders used by this dataset.
    class_dirs = {
        p.name.lower(): p for p in data_dir.iterdir() if p.is_dir()
    }
    if not {"negative", "positive"}.issubset(class_dirs):
        raise SystemExit(f"Expected Negative/ and Positive/ folders directly inside {data_dir}")
    # Store graphs in this run's output folder.
    out = Path(os.environ["CRACK_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    counts, samples = {}, {}
    # Count images in each class and keep up to four examples.
    for label in ["negative", "positive"]:
        files = sorted(p for p in class_dirs[label].rglob("*")
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        counts[label.title()] = len(files)
        samples[label.title()] = files[:4]
        print(f"{label.title()}: {len(files)} images")

    # Bar graph compares the number of images in each class.
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(["No crack", "Crack"], [counts["Negative"], counts["Positive"]],
           color=["#4c8bf5", "#f28b82"])
    ax.set(title="Dataset class distribution", ylabel="Number of images")
    fig.tight_layout()
    fig.savefig(out / "class_counts.png", dpi=150)
    plt.close(fig)

    # Show sample images so the classes can be viewed directly.
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for row, label in enumerate(["Negative", "Positive"]):
        for col, image_path in enumerate(samples[label]):
            with Image.open(image_path) as image:
                axes[row, col].imshow(image.convert("RGB"))
            axes[row, col].set_title(label)
            axes[row, col].axis("off")
        for col in range(len(samples[label]), 4):
            axes[row, col].axis("off")
    fig.suptitle("Example concrete surface images")
    fig.tight_layout()
    fig.savefig(out / "sample_images.png", dpi=150)
    plt.close(fig)
    print(f"Exploration graphs saved in {out}")


if __name__ == "__main__":
    main()
