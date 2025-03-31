from functools import partial
from pathlib import Path

import mlflow
from src.utils.dropblock import DropBlock1D
import tensorflow as tf

from experiments.data import load_dataset
from experiments.mixed.layers import ResBlock
from experiments.plot import log_predictions_plot
from experiments.run import eval2, train
from experiments.setup import setup_experiment
from src.fnn.convolution import FunctionalConvolution
from src.fnn.dense import FunctionalDense
from src.spatialcnn.layers import SpatialFilteringLayer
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

        model = tf.keras.Sequential()
        model.add(tf.keras.Input(shape=(window_size, 4)))

        # STEM
        model.add(DropBlock1D(keep_prob=0.9, block_size=3))
        model.add(SpatialFilteringLayer(16))
        model.add(
            FunctionalConvolution(
                n_filters=64,
                basis_options={"n_functions": 9, "resolution": 128, "basis_type": "Fourier"},
                padding="SAME",
            )
        )
        model.add(tf.keras.layers.BatchNormalization())
        model.add(DropBlock1D(keep_prob=0.9, block_size=9))
        model.add(tf.keras.layers.Activation("elu"))

        # BODY
        model.add(ResBlock(64, kernel_size=9, use_dropblock=True))
        model.add(ResBlock(64, kernel_size=9, use_dropblock=True))

        model.add(ResBlock(96, kernel_size=9, use_dropblock=True))
        model.add(ResBlock(96, kernel_size=9, use_dropblock=True))
        model.add(ResBlock(96, kernel_size=9, use_dropblock=True))
        model.add(ResBlock(96, kernel_size=9, use_dropblock=True))

        # HEAD
        model.add(
            FunctionalDense(
                256,
                {"n_functions": 20, "resolution": window_size, "basis_type": "Fourier"},
            )
        )
        model.add(tf.keras.layers.BatchNormalization())
        model.add(DropBlock1D(keep_prob=0.9, block_size=9))
        model.add(tf.keras.layers.Activation("elu"))
        model.add(
            FunctionalDense(
                256,
                {"n_functions": 20, "resolution": window_size, "basis_type": "Fourier"},
            )
        )
        model.add(tf.keras.layers.BatchNormalization())
        model.add(DropBlock1D(keep_prob=0.9, block_size=9))
        model.add(tf.keras.layers.Activation("elu"))
        model.add(
            FunctionalDense(
                2,
                {"n_functions": 20, "resolution": window_size, "basis_type": "Fourier"},
                pooling=True,
                activation="linear",
            )
        )

        return model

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
        model = get_model(config, None)

    # config["train"].setdefault("fit_params", {})["callbacks"] = [
    #     tf.keras.callbacks.EarlyStopping(
    #         monitor="val_med",
    #         patience=config["train"]["epochs"] / 5,
    #         min_delta=0,
    #         mode="min",
    #         start_from_epoch=config.get("train", {}).get("epochs") // 2,
    #         restore_best_weights=True,
    #     )
    # ]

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
