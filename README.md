# Pascal VOC Dataset - Deep Learning

This repository contains a deep learning project for semantic segmentation using the Pascal VOC 2012 dataset.

The main goal of the project is to train a computer vision model that predicts a semantic class for every pixel in an image. In addition to the segmentation task, the project also includes an auxiliary classification head that predicts which object classes are present in the full image.

## Project Overview

This project focuses on semantic segmentation, a computer vision task where the model assigns a class label to each pixel of an image.

For example, in an image containing a person, a car and background, the model should predict which pixels belong to the person, which pixels belong to the car and which pixels belong to the background.

The project includes:

- loading and analyzing the Pascal VOC 2012 dataset
- visualizing images and segmentation masks
- checking image sizes and class distribution
- preprocessing images and masks
- applying data augmentation
- training a DeepLabV3 model with a ResNet-50 backbone
- fine-tuning a pretrained model
- adding an auxiliary classification head
- comparing a baseline model, a fine-tuned model and a multi-task model
- evaluating the models using segmentation and classification metrics
- visualizing predicted segmentation masks

## Dataset

The dataset used in this project is Pascal VOC 2012.

Pascal VOC 2012 is a real-world computer vision dataset that contains natural images with annotated objects. It is commonly used for tasks such as object detection and semantic segmentation.

In this project, the semantic segmentation part of Pascal VOC 2012 is used.

Dataset details:

- training images: 1464
- validation images: 1449
- segmentation classes: 21
- object classes: 20
- background class: 1
- ignore label: 255

The 20 object classes are:

```text
aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow,
diningtable, dog, horse, motorbike, person, pottedplant, sheep,
sofa, train, tvmonitor
```

The dataset is loaded directly with:

```python
torchvision.datasets.VOCSegmentation
```

The notebook downloads the dataset automatically when `download=True` is used, so the dataset does not need to be manually included in the repository.

## Repository Structure

```text
.
├── DeepLearning.ipynb
├── Deep_Learning Pal Roland.pdf
├── requirements.txt
└── README.md
```

After running the notebook, the following folders are created automatically:

```text
data/
models/
outputs/
outputs/figures/
outputs/metrics/
```

These folders are used for the downloaded dataset, saved checkpoints, generated plots and evaluation outputs.

## Notebook Structure

The notebook is organized into the following main sections:

1. Setup and reproducibility
2. Dataset choice and analysis
3. Data cleaning and preprocessing
4. Data augmentation
5. Model and architecture
6. Fine-tuning
7. Adding a new auxiliary head
8. Experiments and evaluation
9. Visual results
10. Conclusions
11. Export requirements

## Data Analysis

Before training the model, the dataset is analyzed to understand its structure and limitations.

The analysis includes:

- displaying image and mask examples
- checking the number of training and validation samples
- analyzing image resolutions
- checking the available segmentation labels
- verifying that the masks contain valid Pascal VOC labels
- analyzing the class distribution
- computing the average number of objects per image

The images in Pascal VOC do not all have the same size, so they are resized before training. A size of `256 x 256` is used as a balance between training speed and preserving visual detail.

## Data Cleaning and Preprocessing

The preprocessing pipeline prepares both images and masks for semantic segmentation.

The project checks for:

- missing image files
- missing mask files
- corrupted images or masks
- overlap between training and validation splits
- invalid mask labels

No important dataset integrity problems were found.

The preprocessing steps include:

- converting images to RGB
- resizing images to `256 x 256`
- resizing masks to `256 x 256`
- using bilinear interpolation for images
- using nearest-neighbor interpolation for masks
- converting images to PyTorch tensors
- normalizing images using ImageNet mean and standard deviation
- converting masks to integer tensors
- keeping label `255` as an ignore label during training

The ignore label is important because some pixels in Pascal VOC are not meant to contribute to the loss.

## Data Augmentation

Data augmentation is applied only to the training set. The validation set is kept deterministic in order to make evaluation stable.

The augmentation pipeline includes:

- random horizontal flip
- random resized crop
- color jitter

For segmentation, the image and mask must stay aligned. Because of this, geometric transformations such as flipping and cropping are applied to both the image and the mask.

Color jitter is applied only to the image, not to the mask, because the mask contains class labels and should not be modified like a normal image.

## Model Architecture

The main model used in this project is:

```text
DeepLabV3 + ResNet-50 backbone
```

DeepLabV3 is used for semantic segmentation because it can produce pixel-level predictions. ResNet-50 is used as the backbone because it is a strong convolutional neural network that can extract useful visual features such as edges, shapes, textures and object parts.

The model uses ImageNet pretrained weights for the backbone. This helps the model start with useful general image features instead of learning everything from zero.

The original segmentation head is adapted to output 21 classes:

```text
20 Pascal VOC object classes + background
```

The segmentation output has the following shape:

```text
[batch_size, 21, height, width]
```

This means that for every pixel, the model outputs scores for the 21 semantic classes.

## Fine-tuning Strategy

The project uses a step-by-step fine-tuning strategy.

At the beginning, the ResNet-50 backbone is frozen and only the segmentation head is trained. This allows the new segmentation head to learn the Pascal VOC classes without changing the pretrained backbone too aggressively.

Then, deeper backbone layers are gradually unfrozen so that the model can adapt better to the dataset.

The fine-tuning setup uses:

- loss function: `CrossEntropyLoss`
- ignore index: `255`
- optimizer: `AdamW`
- scheduler: `CosineAnnealingLR`
- image size: `256 x 256`
- batch size: `4`
- number of fine-tuning epochs: `5`
- smaller learning rate for the pretrained backbone
- larger learning rate for the new segmentation head

This setup keeps the pretrained knowledge from ImageNet while still allowing the model to adapt to Pascal VOC.

## Auxiliary Classification Head

Besides the segmentation head, the project adds a second head for image-level multi-label classification.

The two heads are:

```text
Segmentation head:
predicts the class of every pixel

Classification head:
predicts which object classes are present in the image
```

The classification head does not predict masks. Instead, it looks at the full image representation and predicts the presence of the 20 Pascal VOC object classes.

The classification output has the following shape:

```text
[batch_size, 20]
```

The background class is not used in the classification head because the goal is to predict object presence.

The classification head is built with:

- adaptive average pooling
- flatten layer
- linear layer from 2048 to 512
- ReLU activation
- dropout with probability 0.3
- final linear layer from 512 to 20

The final multi-task loss combines the segmentation loss and the classification loss:

```text
Total Loss = Segmentation Loss + 0.2 * Classification Loss
```

The classification loss has a smaller weight because semantic segmentation remains the main task.

## Evaluation

The project compares three model versions:

1. baseline model
2. fine-tuned segmentation model
3. multi-task model with the auxiliary classification head

For semantic segmentation, the project uses:

- segmentation loss
- pixel accuracy
- mean IoU

For the auxiliary classification head, the project uses:

- classification loss
- multi-label classification accuracy
- micro F1-score

## Results

The final comparison from the notebook is:

| Model | Segmentation Loss | Pixel Accuracy | mIoU | Classification Loss | Classification Accuracy | Classification Micro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3.0107 | 0.1166 | 0.0147 | - | - | - |
| Fine-tuned | 0.4366 | 0.8683 | 0.4178 | - | - | - |
| Multi-task head | 0.4039 | 0.8743 | 0.4303 | 0.1770 | 0.9451 | 0.3962 |

The results show that fine-tuning is very important for this task. The baseline model performs poorly, while the fine-tuned model improves the segmentation results significantly.

The multi-task model obtains the best segmentation results in this run, reaching the highest mIoU and pixel accuracy. The auxiliary classification head also learns useful image-level information about the object classes present in each image.

## Visual Results

The notebook also includes visual predictions from the validation set.

Each visual example shows:

- the input image
- the ground truth segmentation mask
- the predicted segmentation mask

These visual results help evaluate the model beyond numerical metrics. They show where the model predicts object regions correctly and where it still makes mistakes, especially around object borders or smaller objects.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Pillow
- tqdm
- Jupyter Notebook

## How to Run

Clone the repository:

```bash
git clone https://github.com/palroland21/Pascal_VOC_Dataset-Deep_Learning.git
```

Open the project folder:

```bash
cd Pascal_VOC_Dataset-Deep_Learning
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

If the generated requirements file does not work on a different machine, the core dependencies can be installed manually:

```bash
pip install torch torchvision numpy pandas matplotlib pillow tqdm scikit-learn jupyter
```

Then start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
DeepLearning.ipynb
```

Run the cells from top to bottom.

A GPU is recommended because the project trains a deep learning model. The notebook can also run on CPU, but training will be much slower.

## Notes

The dataset is downloaded automatically by the notebook into the `data/` folder.

Model checkpoints and generated outputs are saved during execution in the `outputs/` and `models/` folders.

The included PDF file contains the written documentation of the project, including the methodology, experiments, results and conclusions.

## Possible Improvements

Some possible future improvements are:

- training for more epochs
- using a larger image size
- trying a different backbone
- experimenting with another segmentation architecture
- tuning the classification loss weight
- adding more detailed per-class IoU analysis
- improving the auxiliary classification head
- testing the model on more diverse images

## Conclusion

This project implements a complete semantic segmentation workflow on Pascal VOC 2012.

The main model is DeepLabV3 with a ResNet-50 backbone. The project includes dataset analysis, preprocessing, augmentation, fine-tuning, multi-task learning with an auxiliary classification head, evaluation with segmentation metrics and visual inspection of predictions.

The final results show that fine-tuning improves the segmentation model significantly, and that adding an auxiliary classification head can slightly improve the segmentation performance while also providing image-level object predictions.
