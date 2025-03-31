from functools import partial
from pathlib import Path

import mlflow
from src.constants import RECORD_DTYPES_PROCESSED, RECORD_NAMES_PROCESSED
import tensorflow as tf

from experiments.data import load_dataset
from experiments.mixed.layers import FunctionalResBlock, Stem
from experiments.plot import log_predictions_plot
from experiments.run import eval2, train
from experiments.setup import setup_experiment
from src.fnn.dense import FunctionalDense
from src.tfdata.maps import map_to_butter_bandpass_filtered, map_to_notch_filtered

CURRENT_PATH = Path(__file__).parent

with setup_experiment(CURRENT_PATH) as setup:
    config = setup.config

    # Load the dataset with the notch and butter bandpass filters
    if config.get("data", {}).get("filtered", False):
        sample_maps = [
            partial(map_to_notch_filtered, freq=60),
            partial(map_to_notch_filtered, freq=50),
            map_to_butter_bandpass_filtered,
        ]
    else:
        sample_maps = []

    load_dataset = partial(
        load_dataset,
        sample_maps=sample_maps,
        record_names=RECORD_NAMES_PROCESSED,
        record_dtypes=RECORD_DTYPES_PROCESSED,
    )

    load_train_dataset = partial(
        load_dataset,
        window_filters=[
            lambda window: tf.reduce_max(window["blink_probability"]) < 0.3,
            # lambda window: tf.reduce_mean(tf.cast(window["state"] == "moving", tf.float32)) > 0.75,
            # lambda window: tf.reduce_max(window["max_filt_voltage"]) < 100,
            # lambda window: tf.reduce_max(window["gaze_stimulus_agreement"]) < 220,
        ],
        # _to_xy=to_xy,
    )

    def get_model(config, params):
        window_size = config.get("model", {}).get("window_size", 128)

        model = tf.keras.Sequential()
        model.add(tf.keras.Input(shape=(window_size, 4)))
        model.add(Stem())

        # BODY
        model.add(FunctionalResBlock(64, functional=False))
        model.add(FunctionalResBlock(64, functional=False))
        model.add(
            tf.keras.layers.AveragePooling1D(
                pool_size=2, 
                strides=2,
            )
        )

        model.add(FunctionalResBlock(112, functional=False))
        model.add(FunctionalResBlock(112, functional=False))
        model.add(
            tf.keras.layers.AveragePooling1D(
                pool_size=2, 
                strides=2,
            )
        )

        # HEAD
        model.add(tf.keras.layers.Conv1D(512, 12, activation="linear"))
        model.add(tf.keras.layers.GlobalAveragePooling1D())
        model.add(tf.keras.layers.Activation("elu"))
        model.add(tf.keras.layers.Dense(512, activation="elu"))
        model.add(tf.keras.layers.Dense(2, activation="linear"))

        return model

    train_ds, train_ds_info = load_train_dataset(config, "train")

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
        model = get_model(config, None)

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
