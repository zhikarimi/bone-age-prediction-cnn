from typing import Tuple
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPool2D
from tensorflow.keras.models import Sequential


def build_mae_in_months_metric(mean_bone_age: float, std_bone_age: float):
    """Return a Keras metric computing Mean Absolute Error converted back to months."""

    def mae_in_months(y_true, y_pred):
        true_months = std_bone_age * y_true + mean_bone_age
        pred_months = std_bone_age * y_pred + mean_bone_age
        return tf.keras.metrics.mean_absolute_error(true_months, pred_months)

    mae_in_months.__name__ = "mae_in_months"
    return mae_in_months


def build_bone_age_cnn(
    mean_bone_age: float,
    std_bone_age: float,
    input_shape: Tuple[int, int, int] = (200, 200, 3),
) -> Sequential:
    """Build and compile the CNN model for bone age regression."""
    model = Sequential(
        [
            Conv2D(32, 3, padding="same", activation="relu", input_shape=input_shape, use_bias=True),
            MaxPool2D(),
            Conv2D(32, 3, padding="same", activation="selu", use_bias=True),
            MaxPool2D(),
            Conv2D(32, 3, padding="same", activation="selu", use_bias=True),
            MaxPool2D(),
            Conv2D(32, 3, padding="same", activation="selu", use_bias=True),
            MaxPool2D(),
            Conv2D(64, 3, padding="same", activation="selu", use_bias=True),
            MaxPool2D(),
            Conv2D(64, 3, padding="same", activation="selu", use_bias=True),
            MaxPool2D(),
            Dropout(0.2),
            Flatten(),
            Dense(64, activation="relu", use_bias=True),
            Dense(4, activation="linear", use_bias=True),
        ]
    )

    mae_metric = build_mae_in_months_metric(mean_bone_age, std_bone_age)
    model.compile(loss="mse", optimizer="adam", metrics=[mae_metric])
    return model