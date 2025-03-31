from functools import partial
from pathlib import Path

import mlflow
import numpy as np
from src.spatialcnn.layers import ResBlock, SpatialFilteringLayer
import tensorflow as tf

from experiments.data import load_dataset
from experiments.plot import log_predictions_plot
from experiments.run import eval2, train
from experiments.setup import setup_experiment
from src.constants import RECORD_DTYPES_PROCESSED, RECORD_NAMES_PROCESSED
from src.fnn.convolution import FunctionalConvolution
from src.fnn.dense import FunctionalDense
from src.spatialcnn.model import SpatialFilterCNN
from src.tfdata.maps import map_to_lowpass_filtered, map_to_notch_filtered

CURRENT_PATH = Path(__file__).parent

with setup_experiment(CURRENT_PATH) as setup:
    config = setup.config

    def to_xy(window):
        X = tf.stack(
            [window["eeg_tp9"], window["eeg_af7"], window["eeg_af8"], window["eeg_tp10"]],
            axis=1,
        )

        # Use the shifted stimulus as target
        y = tf.stack([window["shifted_stimulus_x"][-1], window["shifted_stimulus_y"][-1]])

        return X, y

    load_dataset = partial(
        load_dataset,
        sample_maps=[
            partial(map_to_notch_filtered, freq=60),
            partial(map_to_notch_filtered, freq=50),
            # map_to_lowpass_filtered,
        ],
        window_filters=[
            lambda window: tf.reduce_max(window["blink_probability"]) < 0.3,
            lambda window: tf.reduce_mean(tf.cast(window["state"] == "moving", tf.float32)) > 0.75,
            # lambda window: tf.reduce_max(window["max_filt_voltage"]) < 100,
            # lambda window: tf.reduce_max(window["gaze_stimulus_agreement"]) < 220,
        ],
        record_names=RECORD_NAMES_PROCESSED,
        record_dtypes=RECORD_DTYPES_PROCESSED,
        _to_xy=to_xy,
    )

    def get_model(config, params):
        window_size = config.get("model", {}).get("window_size", 128)

        layers = [tf.keras.Input(shape=(window_size, 4)), tf.keras.layers.Dropout(0.1)]

        if params["spatial_filtering"]:
            layers.append(SpatialFilteringLayer(N=params["N_S"]))

        layers.extend(
            [
                ResBlock(N=params["N_1"], equaly_sized=params["equaly_sized"]),
                ResBlock(N=params["N_2"], equaly_sized=params["equaly_sized"]),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(
                    256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01)
                ),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(2, activation="linear"),
            ]
        )

        return tf.keras.Sequential(layers)

    params = {
        "window_size": 1024,
        "learning_rate": 0.016,
        "spatial_filtering": True,
        "equaly_sized": True,
        "N_S": 16,
        "N_1": 84,
        "N_2": 105,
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
