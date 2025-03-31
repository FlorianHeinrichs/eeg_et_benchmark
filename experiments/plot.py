import tempfile
from typing import Dict

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt

from src.plot import plot_saccades_predictions, plot_smooth_predictions


def log_ds_plot(config: Dict, ds: tf.data.Dataset, name: str):
    """
    Create a plot of 16 random samples from the dataset
    """

    fig, axs = plt.subplots(4, 4, figsize=(10, 6), sharex=True, sharey=True)

    samples = list(ds.take(16))

    for i, (row, col) in enumerate(np.ndindex((4, 4))):
        sample_x, sample_y = samples[i]

        axs[row, col].plot(sample_x)

        axs[row, col].set_title(f"({sample_y[0]:.2f}, {sample_y[1]:.2f})")

    fig.tight_layout()

    # Save the figure to a temporary file
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False, mode="w+b") as temp:
        fig.savefig(temp.name)

        # Log the figure file as an artifact
        mlflow.log_artifact(temp.name, name)


def log_predictions_plot(
    config: Dict, model: tf.keras.Model, ds: tf.data.Dataset, name: str = "predictions_plot"
):
    if config.get("task") in ["level-1-saccades", "level-2-saccades"]:
        fig_list, _ = plot_saccades_predictions(model, ds, config.get("task"))
    elif config.get("task") in ["level-1-smooth", "level-2-smooth"]:
        fig_list, _ = plot_smooth_predictions(model, ds, config.get("task"))
    else:
        raise ValueError("Invalid task")

    # Save and log the figure files as artifacts
    for fig in fig_list:
        # Save figure to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False, mode="w+b") as temp:
            fig.savefig(temp.name)

            # Log the figure file as an artifact
            mlflow.log_artifact(temp.name, name)
