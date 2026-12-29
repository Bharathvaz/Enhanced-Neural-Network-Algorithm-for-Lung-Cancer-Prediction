# Enhanced Neural Network Algorithm for Lung Cancer Prediction

Classifies chest CT images into four groups (adenocarcinoma, large cell carcinoma, squamous cell carcinoma and normal) with two pretrained networks, VGG16 and MobileNetV2, and shows the result in a Django web page.

This is the code behind our final-year project at Vellore Institute of Technology and the paper [Enhanced Artificial Neural Network Algorithm for Predicting Lung Cancer](https://ieeexplore.ieee.org/document/10738954) (IEEE ICEECT 2024).

> For learning only. This is not a medical device and must not be used for diagnosis.

## Results from 2024

| Model | Test accuracy in the paper | Test accuracy in the saved notebook |
|---|---|---|
| VGG16 | 81.67% | 85.83% |
| MobileNetV2 | **94.17%** | 95.83% |

The two columns are separate training runs of the same method. The notebook, with its saved output, is in [`notebooks/Lung_Cancer_2024.ipynb`](notebooks/Lung_Cancer_2024.ipynb).

## Results from December 2026

The 2024 method and a corrected one, each repeated with eight random splits on the 613 images of the public dataset:

| Model | Paper | 2024 method, average | Corrected method, average | Corrected method, range |
|---|---|---|---|---|
| VGG16 | 81.67% | 80.7% | 70.7% | 63.5% to 80.8% |
| MobileNetV2 | 94.17% | 94.1% | **83.0%** | 77.9% to 85.6% |

The 2024 method gives the same accuracy as the paper, so the paper's numbers can be reproduced. The corrected numbers are lower because they are a fairer test:

- **Repeated images.** The 2024 method balanced the classes by sampling images with replacement and split them afterwards, so copies of one image could land in both sets. The dataset also has exact copies of its own: only 516 of the 613 images are different. On average, 65% of the test images were also in the training set.
- **Validation.** The 2024 method used the test set for validation too.

The corrected method (`clean`, the default) drops exact copies, sets the test images aside first, and balances only the training images. It also scales pixels the way each network was trained on ImageNet, so the split is the main difference between the two methods but not the only one.

One limit remains: the dataset has no patient numbers, so different slices from one patient may still be on both sides of the split. The real accuracy on new patients could be lower.

Every run is in [`results/comparison.json`](results/comparison.json). To repeat them (about three minutes on an 8-core Mac):

```bash
python -m lungcancer.compare --data Dataset
```

## What is original and what is rebuilt

The project folder from 2024 was lost. The notebook is the original file. In December 2026 the training code was rebuilt from it as a package, and the web page was written again from the report. The clean split, the comparison, the pixel scaling, the tests and the upload checks are new. Both networks have the same layers and number of parameters as in the notebook.

## How it works

1. Read each image, drop exact copies, and resize it to 224 x 224.
2. Split into training, validation and test sets with the same class mix.
3. Balance the training set.
4. Train new classifier layers on top of a frozen network pretrained on ImageNet.
5. Save the model, its accuracy for each class, a confusion matrix and a chart.

## Run it

You need Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Get the images.** Download the public [Chest CT-Scan images dataset](https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images) and put its `train` folder here as `Dataset`. It has 613 images, with the same number in each class as the 2024 notebook.

**Train both models.** The first run also downloads the ImageNet weights.

```bash
python -m lungcancer.train --data Dataset
```

To repeat the 2024 method, add `--split original --out models/original`.

**Open the web page** at http://localhost:8000:

```bash
python web/manage.py runserver
```

**Classify one image** without the page:

```bash
python -m lungcancer.predict scan.png --model mobilenetv2
```

**Run the tests.** They use small made-up images and download nothing.

```bash
python -m pytest
```

## Folders

| Path | What it holds |
|---|---|
| `lungcancer/` | Loading, splitting, models, training and prediction |
| `web/` | The Django page. Uploads stay in memory and are never saved |
| `tests/` | Tests for the split, the models and the page |
| `results/` | Accuracy of every run in the December 2026 comparison |
| `notebooks/` | The original 2024 notebook |

## Authors

Narravula Bharathvaz Reddy, Settipalle Sai Ganesh Reddy and Karthik Chidurala, guided by Dr. K. Krishna Rani Samal, Vellore Institute of Technology.
