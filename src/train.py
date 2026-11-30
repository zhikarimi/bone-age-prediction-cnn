import argparse
import datetime
import os
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)

from data_pipeline import create_data_generators, load_bone_age_splits
from model import build_bone_age_cnn


def plot_error_history(history, output_path: str) -> None:
    """Plot training and validation MAE in months across epochs."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(history.history["mae_in_months"], label="Train")
    ax.plot(history.history["val_mae_in_months"], label="Val")
    ax.set_title("Model Error (MAE in Months)")
    ax.set_ylabel("Error (Months)")
    ax.set_xlabel("Epoch")
    ax.legend(loc="upper right")
    ax.grid(True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_sample_predictions(
    model,
    test_x,
    test_y,
    mean_bone_age: float,
    std_bone_age: float,
    output_path: str,
) -> None:
    """Save an 8-sample grid comparing ground-truth and predicted age in years."""
    preds_z = model.predict(test_x, batch_size=32, verbose=0)
    pred_months = mean_bone_age + std_bone_age * preds_z[:, 0]
    test_months = mean_bone_age + std_bone_age * test_y

    order = np.argsort(test_y)
    selected = order[np.linspace(0, len(order) - 1, 8).astype(int)]

    fig, axs = plt.subplots(4, 2, figsize=(15, 24))
    for idx, ax in zip(selected, axs.flatten()):
        ax.imshow(test_x[idx], cmap="bone")
        ax.set_title(
            f"Age: {test_months[idx] / 12.0:.2f}Y\n"
            f"Predicted Age: {pred_months[idx] / 12.0:.2f}Y"
        )
        ax.axis("off")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN for Bone Age Prediction.")
    parser.add_argument("--train-csv", default="boneage-training-dataset.csv")
    parser.add_argument("--train-dir", default="bone_age/train/")
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logs_root = os.path.join(args.output_dir, "logs")
    run_log_dir = os.path.join(logs_root, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    checkpoint_path = os.path.join(args.output_dir, "best_model.h5")

    df_train, df_valid, mean_bone_age, std_bone_age = load_bone_age_splits(
        train_csv=args.train_csv,
        train_dir=args.train_dir,
    )
    train_gen, valid_gen, test_x, test_y = create_data_generators(
        df_train=df_train,
        df_valid=df_valid,
        train_dir=args.train_dir,
        batch_size=args.batch_size,
    )

    model = build_bone_age_cnn(mean_bone_age, std_bone_age)
    summary_path = os.path.join(args.output_dir, "model_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as fh:
        model.summary(print_fn=lambda line: fh.write(line + "\n"))

    callbacks = [
        TensorBoard(log_dir=run_log_dir, histogram_freq=1),
        EarlyStopping(monitor="val_loss", patience=5, mode="min"),
        ModelCheckpoint(checkpoint_path, monitor="val_loss", mode="min", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=10, min_delta=1e-4),
    ]

    history = model.fit(
        train_gen,
        steps_per_epoch=args.steps_per_epoch,
        validation_data=valid_gen,
        validation_steps=1,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    plot_error_history(history, os.path.join(args.output_dir, "model_error.png"))
    if os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)
    save_sample_predictions(
        model,
        test_x,
        test_y,
        mean_bone_age,
        std_bone_age,
        os.path.join(args.output_dir, "trained_image.png"),
    )


if __name__ == "__main__":
    main()