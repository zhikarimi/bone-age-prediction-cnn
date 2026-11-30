import os
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def load_bone_age_splits(
    train_csv: str,
    train_dir: str,
    test_size: float = 0.2,
    random_state: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Load training CSV metadata, normalize bone age via z-score, and split train/val."""
    train_df = pd.read_csv(train_csv)
    train_df["id"] = train_df["id"].apply(lambda x: str(x) + ".png")
    train_df["gender"] = train_df["male"].apply(lambda x: "male" if x else "female")

    mean_bone_age = float(train_df["boneage"].mean())
    std_bone_age = float(train_df["boneage"].std())
    train_df["bone_age_z"] = (train_df["boneage"] - mean_bone_age) / std_bone_age

    df_train, df_valid = train_test_split(
        train_df, test_size=test_size, random_state=random_state
    )
    return df_train, df_valid, mean_bone_age, std_bone_age


def create_data_generators(
    df_train: pd.DataFrame,
    df_valid: pd.DataFrame,
    train_dir: str,
    batch_size: int = 32,
    target_size: Tuple[int, int] = (200, 200),
    seed: int = 42,
):
    """Create augmented training and standard validation DataFrame generators."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    valid_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=df_train,
        directory=train_dir,
        x_col="id",
        y_col="bone_age_z",
        batch_size=batch_size,
        seed=seed,
        shuffle=True,
        class_mode="raw",
        flip_vertical=True,
        color_mode="rgb",
        target_size=target_size,
    )

    validation_generator = valid_datagen.flow_from_dataframe(
        dataframe=df_valid,
        directory=train_dir,
        x_col="id",
        y_col="bone_age_z",
        batch_size=batch_size,
        seed=seed,
        shuffle=True,
        class_mode="raw",
        flip_vertical=True,
        color_mode="rgb",
        target_size=target_size,
    )

    sample_batch_size = min(len(df_valid), 2523)
    test_x, test_y = next(
        valid_datagen.flow_from_dataframe(
            dataframe=df_valid,
            directory=train_dir,
            x_col="id",
            y_col="bone_age_z",
            target_size=target_size,
            batch_size=sample_batch_size,
            class_mode="raw",
        )
    )
    return train_generator, validation_generator, test_x, test_y