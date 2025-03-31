from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf

from experiments.data import load_dataset
from experiments.plot import log_predictions_plot
from experiments.run import eval2, train
from experiments.setup import setup_experiment
from src.fnn.convolution import FunctionalConvolution
from src.fnn.dense import FunctionalDense
from src.tfdata.maps import map_to_butter_bandpass_filtered, map_to_notch_filtered

CURRENT_PATH = Path(__file__).parent

with setup_experiment(CURRENT_PATH) as setup:
    config = setup.config

    # Load the dataset with the notch and butter bandpass filters
    if config.get("data", {}).get("filtered", False):
        load_dataset = partial(
            load_dataset, sample_maps=[map_to_notch_filtered, map_to_butter_bandpass_filtered]
        )

    def get_model(config, params):
        window_size = config.get("model", {}).get("window_size", 128)

        layers = []

        input_shape = (window_size, 4)
        layers.append(tf.keras.layers.Input(shape=input_shape))
        norm_axes = list(range(len(input_shape) - 1))
        layers.append(
            tf.keras.layers.LayerNormalization(
                axis=norm_axes,
                center=False,
                scale=False,
                epsilon=1e-10,
            )
        )
        for i in range(params["depth"]):
            layers.append(
                FunctionalConvolution(
                    n_filters=params[f"n_filters"],
                    basis_options={
                        "n_functions": params["n_functions"],
                        "resolution": params[f"resolution"],
                        "basis_type": params[f"basis_type_conv"],
                    },
                    activation=params["activation"],
                )
            )
            if params["activation"] == "linear":
                layers.append(
                    tf.keras.layers.LayerNormalization(
                        axis=[1],
                        center=False,
                        scale=False,
                        epsilon=1e-10,
                    )
                )
        layers.append(
            FunctionalDense(
                n_neurons=2,
                pooling=True,
                activation="linear",
                basis_options={
                    "n_functions": params["n_functions"],
                    "resolution": int(
                        window_size
                        + np.sum([1 - params[f"resolution"] for i in range(params["depth"])])
                    ),
                    "basis_type": params["basis_type_dense"],
                },
            )
        )

        return tf.keras.Sequential(layers)

    params = {
        "window_size": 553,
        "learning_rate": 0.017114249856391033,
        "activation": "linear",
        "n_functions": 6,
        "depth": 5,
        "basis_type_dense": "Fourier",
        "n_filters": 12,
        "basis_type_conv": "Legendre",
        "resolution": 99,
    }
    mlflow.log_params(params)

    config.setdefault("model", {})["window_size"] = params["window_size"]
    config.setdefault("model", {}).setdefault("optimizer_params", {})["learning_rate"] = params[
        "learning_rate"
    ]

    train_ds, train_ds_info = load_dataset(config, "train")

    val_ds, val_ds_info = load_dataset(config, "validation")

    # Dont shuffle the test dataset, as we need to keep the order for the Precision metric
    test_ds, test_ds_info = load_dataset(config, "test", shuffle=False)

    if config.get("run", {}).get("id", None) is not None and config.get("run", {}).get(
        "load_model", True
    ):
        model = mlflow.tensorflow.load_model(
            f'runs:/{config.get("run", {}).get("id")}/model', keras_model_kwargs={"compile": False}
        )
    else:
        model = get_model(config, params)

    train(config, model, train_ds, val_ds)

    # Note: the batch_size must be greater than the lag for the FirstDifferenceCosineDistance metric
    eval2(config, model, test_ds, batch_size=512)

    # Log the best model
    log_predictions_plot(config, model, test_ds)


# TODO: remove this call to end_run and the following lines
# It is needed for now because a Tensorflow Execption occurs when python.exe closes
# This issue is already tracked: https://github.com/tensorflow/datasets/issues/5355
# For now it seems like I cannot do anything about it...
print("Successfull")
from time import sleep

sleep(5)
