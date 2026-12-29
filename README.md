# Concrete Surface Crack Project

This repository preserves five versions for learning and comparison. Version 4 is the complete, standalone version: it includes the earlier perceptron, XOR, data exploration, ANN, and CNN programs, and adds RNN, LSTM, and GRU. Version 5 contains the complete model library with the updated construction-themed dashboard and saved dataset exploration.

## Version folders

- `Version 1/`: Perceptron OR/AND and MLP XOR logic demonstrations.
- `Version 2/`: Version 1 examples, data exploration, and an ANN crack classifier.
- `Version 3/`: Version 2 examples plus ResNet-18, EfficientNet-B0, and ConvNeXt-Tiny.
- `Version 4/`: all those programs in one version, plus RNN, LSTM, and GRU.
- `Version 5/`: the complete model library with the updated dashboard.

The local dashboard lists the current model library on the left and displays run output and graphs on the right.

## Run in PyCharm

1. Open the project folder in PyCharm and select its `.venv` Python interpreter.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Run `dashboard.py`. Click the dashboard URL printed in the console when you want to open it.
4. Data Exploration opens with saved class counts and sample images. Select a model from the left menu to run it. OR, AND, and XOR do not need images.
5. For ANN, CNN, RNN, LSTM, and GRU, select the extracted dataset root. It must directly contain `Negative/` and `Positive/` folders.
6. Click Run. Console output, metrics, and graphs appear on the page.

## Free Render demo

[Deploy this project to Render](https://render.com/deploy?repo=https://github.com/HemaDurgaMurari/Concrete_Surface_Crack_Project)

The repository includes a `render.yaml` Blueprint for a free Render web service. The public 250 MB dataset archive is hosted separately on Hugging Face, not in GitHub. On Render, the dashboard downloads and extracts it automatically the first time an image-based model is run. The first run can take longer. Render's free filesystem is temporary, so the archive may be downloaded again after a restart or redeploy. Perceptron and XOR examples do not need image data.

Each program shown in the Version 5 dashboard contains its own data-loading, model, training, evaluation and plotting code, following the classroom examples. The RNN, LSTM and GRU read image rows as sequence steps. They classify crack images; they do not require the temperature CSV used in the classroom time-series example.

The public archive is available at [Hugging Face](https://huggingface.co/datasets/murra2728/Concrete_Cracks). It contains 40,000 JPG images: 20,000 Negative and 20,000 Positive, stored in `raw/Negative/` and `raw/Positive/`. The laptop project keeps its original extracted copy under `Data/raw/`; `Data/` remains ignored by Git. Pretrained CNN weights are optional and may require an internet connection on first use.

