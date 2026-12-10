# Concrete Surface Crack Project - Versioned Deep Learning Demos

This project contains four independent, cumulative versions. Version 2 repeats Version 1's programs and adds dataset exploration and ANN. Version 3 repeats the Version 1 and Version 2 programs and adds ResNet-18, EfficientNet-B0 and ConvNeXt-Tiny. Version 4 adds simple RNN, LSTM and GRU image-sequence classifiers for concrete cracks.

## Folder map

- `Version 1/Perceptron/` — OR and AND single-layer perceptrons
- `Version 1/MLP/` — XOR multilayer perceptron
- `Version 2/` — the same Perceptron and MLP demos, plus `Data Exploration/` and `ANN/`
- `Version 3/` — the Version 2 set, plus `CNN/` with ResNet, EfficientNet and ConvNeXt
- `Version 4/RNN/` — simple RNN, LSTM and GRU classifiers using image rows as sequences

The dashboard on the left lists each version and its subfolders. Select a Python file to see its source code. Click **Run selected program** to show console output and generated graphs below. ANN and CNN source views include their shared model/training implementation as well.

## Run in PyCharm

1. Open this folder as a PyCharm project.
2. In PyCharm's terminal, create the project environment once: `py -3.14 -m venv .venv`.
3. In PyCharm Settings, set the interpreter to the project's `.venv` folder.
4. Install packages in the PyCharm terminal: `python -m pip install -r requirements.txt`.
5. Right-click `dashboard.py` and choose **Run 'dashboard'**.
6. The Run window prints the dashboard URL. Open `http://127.0.0.1:8767/` in a browser.
7. Keep the Run window open while using the dashboard. Press **Ctrl+C** in the terminal to stop it.

OR, AND and XOR do not need the concrete image dataset. Version 2 Data Exploration/ANN and Version 3 ANN/CNN and Version 4 RNN/LSTM/GRU need a folder that directly contains `Negative/` and `Positive/`. Choose that folder in the dashboard. The default sample limit is 1,000 images per class; adjust it for a smaller run. Pretrained CNN weights are optional and off by default.

## Models

Perceptron and MLP examples use small logic-gate datasets for teaching. ANN and CNN models classify concrete surface images. Evaluation reports and graphs are shown in the output panel. The CNN options use the PyTorch/Torchvision ResNet-18, EfficientNet-B0 and ConvNeXt-Tiny implementations.
