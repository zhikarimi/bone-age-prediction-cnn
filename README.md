# Bone Age Prediction with CNN

A deep learning project in Python using TensorFlow/Keras to predict pediatric bone age (in months) from left-hand radiograph images via a convolutional neural network (CNN).

## Project Overview

Developed for a neural networks / deep learning course project by **Amirhossein Bavandpour**, **Reza Faraji**, and **Zhiwar Karimi**, accompanied by a presentation deck (`assets/Presentation-NN.pptx`) reviewing clinical bone age assessment (Greulich & Pyle and Tanner–Whitehouse methods), CNN architectures such as BoNet, and training experiments[cite: 55, 56, 57, 58].

## Dataset & Preprocessing

- **Input Data:** Left-hand X-ray images (`bone_age/train/`) paired with metadata from `boneage-training-dataset.csv` (`id`, `boneage` in months, and `male` gender indicator)[cite: 55, 56].
- **Target Normalization:** Computes the mean and standard deviation of `boneage` across the training set and normalizes target values with a z-score transformation, while defining a custom `mae_in_months` metric to report Mean Absolute Error in months[cite: 55, 56].
- **Train/Validation Split & Augmentation:** Splits the training metadata into 80% training and 20% validation (`random_state=1`), resizing images to `200x200` RGB (`rescale=1./255`) with `shear_range=0.1`, `zoom_range=0.1`, horizontal flip, and vertical flip on the generators[cite: 55, 56].
- **Note:** Raw radiograph images, CSV files, saved checkpoints (`best_model.h5`), and log directories are excluded via `.gitignore`.

## Model Architecture & Training

- **CNN Backbone (`src/model.py`):** Sequential network with `Conv2D` and `MaxPool2D` blocks (`32` and `64` filters, `3x3` kernels, `same` padding), `Dropout(0.2)`, `Flatten`, `Dense(64, activation="relu")`, and a `Dense(4, activation="linear")` output layer, compiled with `mse` loss and `adam` optimizer[cite: 55, 56].
- **Callbacks & Plotting (`src/train.py`):** Configures `TensorBoard`, `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`, exports `model_summary.txt`, plots training/validation error curves (`assets/model_error.jpg`), and renders sample test predictions (`trained_image.png`)[cite: 55, 56, 57].

## Project Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── data_pipeline.py
│   ├── model.py
│   └── train.py
├── assets/
│   ├── Presentation-NN.pptx
│   └── model_error.jpg
└── docs/
```

## Installation & Usage

```bash
pip install -r requirements.txt
python src/train.py --train-csv boneage-training-dataset.csv --train-dir bone_age/train/ --epochs 7
```