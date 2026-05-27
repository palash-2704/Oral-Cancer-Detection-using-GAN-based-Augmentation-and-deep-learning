# GAN Oral Cancer Detection

This project contains a Streamlit application and PyTorch training scripts for oral cancer image classification with GAN-based augmentation experiments.

## Features

- EfficientNet-based oral cancer classifier training.
- DCGAN, CycleGAN, and StyleGAN training scripts.
- Image generation and GAN benchmarking utilities.
- Streamlit interface in `app.py`.

## Project Structure

- `app.py` - Streamlit app.
- `main.py` - dataset summary entry point.
- `training/` - training, evaluation, generation, and benchmarking scripts.
- `models/` - classifier and GAN model definitions.
- `utils/` - dataset, transforms, config, and metrics helpers.
- `presentation/` - presentation assets.

## Setup

```bash
pip install -r requirements.txt
```

## Run The App

```bash
streamlit run app.py
```

## Train The Classifier

```bash
python training/train_classifier.py
```

## Data And Outputs

Datasets, generated images, logs, and model checkpoints are intentionally excluded from Git using `.gitignore`. Place local training data under `dataset/` with class folders such as:

```text
dataset/
  normal/
  cancer/
```
