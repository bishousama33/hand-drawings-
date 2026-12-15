<div align="center">

<h1>QuickDraw-CNN</h1>
<h3>3D-Visualized Deep Convolutional Doodle Classifier</h3>

<img src="assets/hero.png" alt="Doodles flowing through a convolutional network" width="100%">

<h3>Lead Author: Yusuf Ayman Abdelraouf Mohamed Tolba</h3>

[![Open in Colab](https://img.shields.io/badge/OPEN_IN-GOOGLE_COLAB-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/engyusufayman06/QuickDraw-CNN/blob/main/Team8_C2_QuickDraw.ipynb)
[![Launch](https://img.shields.io/badge/LAUNCH-3D_INTERACTIVE_SITE-38BDF8?style=for-the-badge&logo=threedotjs&logoColor=white)](https://engyusufayman06.github.io/QuickDraw-CNN/)
[![License](https://img.shields.io/badge/LICENSE-MIT-34D399?style=for-the-badge)](LICENSE)

![stars](https://img.shields.io/github/stars/engyusufayman06/QuickDraw-CNN?style=flat-square&logo=github)
![forks](https://img.shields.io/github/forks/engyusufayman06/QuickDraw-CNN?style=flat-square&logo=github)
![last commit](https://img.shields.io/github/last-commit/engyusufayman06/QuickDraw-CNN?style=flat-square)
![repo size](https://img.shields.io/github/repo-size/engyusufayman06/QuickDraw-CNN?style=flat-square)
![classes](https://img.shields.io/badge/classes-11-0EA5E9?style=flat-square)
![Peak Acc](https://img.shields.io/badge/Peak_Acc-fill_from_weights.json-10B981?style=flat-square)
![4px Shift Acc](https://img.shields.io/badge/4px_Shift_Acc-fill_from_weights.json-F59E0B?style=flat-square)

[Overview](#overview) ·
[Tech Stack](#tech-stack) ·
[Dataset](#dataset) ·
[Conv2D & Shift Test](#conv2d--shift-test) ·
[Architecture](#architecture) ·
[3D & Live Demo](#3d--live-demo) ·
[Quick Start](#quick-start) ·
[Contributors](#contributors) ·
[Citation](#citation)

</div>

---

## Overview

A small CNN that recognizes **11 hand-drawn doodle classes** from Google's Quick, Draw! dataset, built for **Track C2** of the Artificial Neural Networks course (Team 8, Tanta University). The project asks one question: *what happens to the accuracy when the drawing is shifted inside the image?*

To answer it we train a Dense network, a standard CNN and a CNN trained with shift augmentation, then test all of them with the test images moved by 0, 2 and 4 pixels. A browser demo lets you draw a doodle and watch the network process it.

Classes: `apple`, `car`, `cat`, `clock`, `dog`, `fish`, `house`, `star`, `tree`, `umbrella`, `flower`.

## Tech Stack

| Area | Tools |
|---|---|
| Deep learning | TensorFlow / Keras |
| Data and metrics | NumPy, pandas, scikit-learn |
| Plots | Matplotlib |
| Web demo | Plain HTML, CSS and JavaScript (no libraries, no server) |
| Notebook | Google Colab |

## Dataset

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) numpy bitmaps (CC BY 4.0).

- 28x28 grayscale images, white strokes on a black background.
- 5,000 images per class, **55,000** in total.
- Stratified 80/20 split made **before** any preprocessing, so nothing leaks from test to train: 4,000 train and 1,000 test images per class.
- The data is downloaded by the first notebook cell and is not stored in the repo.

## Conv2D & Shift Test

A Dense layer learns one weight for every pixel position, so a drawing moved a few pixels looks like a different input. A convolution slides the same 3x3 filters over the whole image, so a moved stroke still activates the same filters.

`shift_images(X, n)` moves every test image `n` pixels down and right and fills the gap with black. We evaluate each model at **0, 2 and 4 pixels** and report the drop from 0 to 4.

The notebook compares the Dense network, a one-block CNN, a two-block CNN and a two-block CNN with `RandomTranslation` augmentation. The augmented model is the one exported to the demo as the **shift-robust CNN**.

## Architecture

```
INPUT(28x28x1) -> CONV(16f, 3x3, same) -> POOL(2x2) -> CONV(32f, 3x3, same) -> POOL(2x2)
               -> FLATTEN(1568) -> DENSE(64, relu) -> SOFTMAX(11)
```

| Layer | Output | Parameters |
|---|---|---|
| Conv2D 16, 3x3 | 28x28x16 | 160 |
| MaxPool 2x2 | 14x14x16 | 0 |
| Conv2D 32, 3x3 | 14x14x32 | 4,640 |
| MaxPool 2x2 | 7x7x32 | 0 |
| Flatten | 1,568 | 0 |
| Dense 64 | 64 | 100,416 |
| Dense 11 (softmax) | 11 | 715 |
| **Total** | | **105,931** |

The shift-robust model has the same layers plus a `RandomTranslation(0.15, 0.15)` layer in front that only acts during training.

## 3D & Live Demo

Open the [live demo](https://engyusufayman06.github.io/QuickDraw-CNN/) and draw a doodle:

- **Sketch input:** draw with the mouse or a finger; the 28x28 image the network actually sees is shown next to the canvas.
- **Two networks side by side:** the shift-robust CNN and the standard CNN give their top 3 classes live.
- **3D architecture:** drag to orbit, or press *Fly-through*. Layers light up with their activations.
- **Feature maps:** the first 8 filters of the first convolution, updated as you draw.

Everything runs in your browser. The page loads `weights.json`, which the notebook creates in its last cell, and runs the convolutions in plain JavaScript.

To host it on GitHub Pages: put `index.html` and `weights.json` in the repo root, then `Settings > Pages > Deploy from branch > main / root`.

## Quick Start

```bash
git clone https://github.com/engyusufayman06/QuickDraw-CNN.git
cd QuickDraw-CNN
pip install numpy pandas matplotlib pillow scikit-learn tensorflow
jupyter notebook Team8_C2_QuickDraw.ipynb
```

Or open the Colab badge at the top, switch to a GPU runtime and run all cells.

After training, the last notebook cell writes `weights.json` and prints the accuracies at 0 and 4 pixels. Copy those into the **Peak Acc** and **4px Shift Acc** badges above, and commit `weights.json` next to `index.html` to enable the live demo.

```bash
# test the demo locally (a browser blocks fetch() on file:// pages)
python -m http.server 8000     # then open http://localhost:8000
```

## Contributors

Team 8, Faculty of Engineering, Tanta University, Track C2:

1. Mohamed Samir Ahmed El-Sharkawy
2. Samir Hesham Samir Mohamed
3. Waleed Saeed Ibrahim El-Feky
4. Yusuf Ayman Abdelraouf Mohamed Tolba (lead)
5. Abdullah Mamdouh Mohamed Abdelkader Farag
6. Moamen Ahmed Mansour Gobara
7. Abdelrahman Sameh Mokhtar El-Adawy
8. Ziad Tamer Ragab Mohamed Hefny
9. Bishoy Osama Rafla Saad

## Citation

```bibtex
@misc{team8_quickdraw_cnn,
  title  = {QuickDraw-CNN: Shift-Robust Convolutional Doodle Classifier},
  author = {Team 8, Faculty of Engineering, Tanta University},
  year   = {2026},
  url    = {https://github.com/engyusufayman06/QuickDraw-CNN}
}
```

Dataset: Google Creative Lab, *Quick, Draw! Dataset*, CC BY 4.0.
