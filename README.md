# Concrete Surface Crack Project

This repository preserves five versions for learning and comparison. Version 4 is the complete, standalone version: it includes the earlier perceptron, XOR, data exploration, ANN, and CNN programs, and adds RNN, LSTM, and GRU. The laptop copy can keep only `Version 4/`; GitHub retains `Version 1/` through `Version 4/`.

## Version folders

- `Version 1/`: Perceptron OR/AND and MLP XOR logic demonstrations.
- `Version 2/`: Version 1 examples, data exploration, and an ANN crack classifier.
- `Version 3/`: Version 2 examples plus ResNet-18, EfficientNet-B0, and ConvNeXt-Tiny.
- `Version 4/`: all those programs in one version, plus RNN, LSTM, and GRU.
- `Version 5/`: includes the earlier examples and adds a Vision Transformer for concrete crack classification. Its code builds patch embeddings, multi-head attention, feed-forward layers and layer normalization from scratch in PyTorch.

The local dashboard shows the selected version's files on the left, source code on the right, and run output and graphs below.

## Run in PyCharm

1. Open the project folder in PyCharm and select its `.venv` Python interpreter.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Run `dashboard.py` and open `http://127.0.0.1:8767/`.
4. Select a program from the left menu. OR, AND, and XOR do not need images.
5. For data exploration, ANN, CNN, RNN, LSTM, GRU, and Transformer, select the extracted dataset root. It must directly contain `Negative/` and `Positive/` folders.
6. Click Run. Console output, metrics, and graphs appear on the page.

## Free Render demo

[Deploy this project to Render](https://render.com/deploy?repo=https://github.com/HemaDurgaMurari/Concrete_Surface_Crack_Project)

The repository includes a `render.yaml` Blueprint for a free Render web service. The public 250 MB dataset archive is hosted separately on Hugging Face, not in GitHub. On Render, the dashboard downloads and extracts it automatically the first time an image-based model is run. The first run can take longer. Render's free filesystem is temporary, so the archive may be downloaded again after a restart or redeploy. Perceptron and XOR examples do not need image data.

Each program shown in the Version 4 dashboard contains its own data-loading, model, training, evaluation and plotting code, following the classroom examples. The RNN, LSTM and GRU read image rows as sequence steps. They classify crack images; they do not require the temperature CSV used in the classroom time-series example.

The public archive is available at [Hugging Face](https://huggingface.co/datasets/murra2728/Concrete_Cracks). It contains 40,000 JPG images: 20,000 Negative and 20,000 Positive, stored in `raw/Negative/` and `raw/Positive/`. The laptop project keeps its original extracted copy under `Data/raw/`; `Data/` remains ignored by Git. Pretrained CNN weights are optional and may require an internet connection on first use.

