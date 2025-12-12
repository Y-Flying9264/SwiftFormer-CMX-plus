# SwiftFormer-CMX+

A lightweight RGB-X semantic segmentation framework with a SwiftFormer backbone, featuring pixel-wise Attention Gates (AG) and confidence-aware Feature Rectification (FRM+).

![Framework](assets/.Frameworkpng)

---

## Overview

This repository provides training and evaluation code for RGB-X semantic segmentation on NYU-Depth-v2 (RGB-Depth) and MFNet (RGB-Thermal), with modular switches for AG and FRM+.

---

## Datasets

We provide processed, ready-to-run versions (aligned with this repo’s expected folder format).  
Please also refer to the official dataset pages for original releases and licenses.

- NYU-Depth-v2 (processed): https://drive.google.com/file/d/13fQ1YibORV5eAUc6UYiQtFMXFJni5dwY/view?usp=sharing
- MFNet (processed): https://drive.google.com/file/d/1qJOb6zqY9W0o0mKtWufljLgOLZJWfioJ/view?usp=sharing

## Repository Structure

```text
root/
├── dataloader/
├── datasets/
│   ├── NYUDepthv2/
│   ├── MFNet/
├── engine/
├── models/
├── pretrained/
│   ├── segformer/
│   ├── swiftformer/
│   ├── swintransformer/
├── utils/
├── weights/     # put trained checkpoints here for evaluation
├── config.py    # choose dataset config here
├── eval.py
└── train.py
```

------

## Environment

Recommended software setup:

- torch==2.8.0+cu128
- easydict>=1.9
- opencv-python>=4.5.0
- timm>=0.4.10
- scipy>=1.7.0
- tqdm>=4.40.0
- tensorboardX>=2.2

Example installation:

```bash
pip install -r requirements.txt
```

> Notes:
>
> - Install PyTorch + CUDA 12.8 following the official PyTorch instructions for your platform.
> - If you use `thop`/`fvcore` for FLOPs in evaluation, install them separately if needed.

------

## Weights

Backbone pretrained weights:
https://drive.google.com/file/d/1JpRKpyCz8RPKU0_0Zv17orAyUOjQdBEL/view?usp=sharing

Trained checkpoints (for evaluation):
https://drive.google.com/file/d/1gp0KWur_Z7YpDwtgbZmJG14tt88F0XxN/view?usp=sharing

Suggested placement:

```text
pretrained/
├── swiftformer/
├── segformer/
└── swintransformer/

weights/
└── your_checkpoint.pth
```

------

## Quick Start

1. Select dataset/backbone options in `config.py`.
2. Train:

```bash
python train.py
```

1. Evaluate:

- Put the checkpoint into `weights/`
- Set `CKPT_FILE` in `eval.py`

```bash
python eval.py
```

------

## Acknowledgements

This repository strongly depends on the CMX codebase and is developed based on the excellent open-source RGB-X segmentation framework provided by:
https://github.com/huaaaliu/RGBX_Semantic_Segmentation

We sincerely thank the authors and contributors for their work and for making their implementation publicly available.
Please follow the original licenses when using or redistributing any third-party components.
