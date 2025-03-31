import copy
from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf

from experiments.data import load_dataset
from experiments.run import eval2, train
from experiments.setup import setup_experiment
from experiments.templates import tune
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

    def objective(trial, config={}):
        # Create a copy of the config to avoid modifying the original one
        config = copy.deepcopy(config)

        with mlflow.start_run(nested=True) as run:
            mlflow.set_tag("parent_run_id", setup.run.info.run_id)
            mlflow.set_tag("trial_number", str(trial.number))

            trial.set_user_attr("run_id", run.info.run_id)

            params = {
                # We are not tuning epochs, but we track it so that we can manually change it
                # and the sampler can take the change into account
                "epochs": trial.suggest_int(
                    "epochs",
                    # By setting low and high to the same value, we are not tuning epochs
                    config.get("train", {}).get("epochs"),
                    config.get("train", {}).get("epochs"),
                ),
                # In order to change the window size the train_ds, val_ds and test_ds have to be loaded inside the objective function
                "window_size": trial.suggest_int("window_size", 128, 1024),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-1),
                "activation": trial.suggest_categorical("activation", ["elu", "linear"]),
                "n_functions": trial.suggest_int("n_functions", 5, 10),
                "depth": trial.suggest_int("depth", 1, 5),
                "basis_type_dense": trial.suggest_categorical(
                    "basis_type_dense", ["Legendre", "Fourier"]
                ),
                "n_filters": trial.suggest_int("n_filters", 5, 20),
                "basis_type_conv": trial.suggest_categorical(
                    "basis_type_conv", ["Legendre", "Fourier"]
                ),
            }

            # Note: The minimum resolution has to fit into the window size depth times
            params["resolution"] = trial.suggest_int(
                "resolution", 10, params["window_size"] // params["depth"]
            )

            mlflow.log_params({f"tuning_{key}": value for key, value in params.items()})

            config.setdefault("model", {})["window_size"] = params["window_size"]
            config.setdefault("model", {}).setdefault("optimizer_params", {})["learning_rate"] = (
                params["learning_rate"]
            )

            train_ds, train_ds_info = load_dataset(config, "train", log_info=False, log_plot=False)

            # Dont shuffle the test dataset, as we need to keep the order for the FirstDifferenceCosineDistance and Precision metric
            val_ds, val_ds_info = load_dataset(
                config, "validation", log_info=False, log_plot=False, shuffle=False
            )

            model = get_model(config, params)

            train(config, model, train_ds, val_ds)

            # We evaluate the model on the validation dataset during hyperparameter tuning
            # Note: the batch_size must be greater than the lag for the FirstDifferenceCosineDistance metric
            results = eval2(config, model, val_ds, batch_size=512)

        return results[config.get("tuning").get("metric")]

    tune(setup, config, get_model, objective, load_dataset=load_dataset)

# TODO: remove this call to end_run and the following lines
# It is needed for now because a Tensorflow Execption occurs when python.exe closes
# This issue is already tracked: https://github.com/tensorflow/datasets/issues/5355
# For now it seems like I cannot do anything about it...
print("Successfull")
from time import sleep

sleep(5)
