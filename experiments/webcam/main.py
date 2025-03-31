from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from experiments.data import load_dataset
from experiments.setup import setup_experiment
from src.constants import ROOT_PATH
from src.metrics import Correlation, MeanEuclideanDistance, Precision

CURRENT_PATH = Path(__file__).parent

with setup_experiment(CURRENT_PATH) as setup:
    config = setup.config

    task = config.get("task")

    load_dataset = partial(
        load_dataset,
        window_size=1,
        shift=1,
        shuffle=False,
        _to_xy=lambda window: (
            tf.stack([window["gaze_x"][-1], window["gaze_y"][-1]]),
            tf.stack([window["stimulus_x"][-1], window["stimulus_y"][-1]]),
        ),
    )

    train_ds, train_ds_info = load_dataset(config, "train")
    val_ds, val_ds_info = load_dataset(config, "validation")
    test_ds, test_ds_info = load_dataset(config, "test")

    med = MeanEuclideanDistance(name="med")
    precision = Precision(name="precision")
    corr = Correlation(name="corr")
    corr_x = Correlation(name="corr_x", index=0)
    corr_y = Correlation(name="corr_y", index=1)

    metrics = [med, precision, corr, corr_x, corr_y]

    def eval(ds, name):
        ys = []
        xs = []
        for x, y in tqdm(ds.batch(10_000), desc=f"Evaluating {name}"):
            xs.append(x)
            ys.append(y)
        xs = np.concatenate(xs)
        ys = np.concatenate(ys)

        for metric in metrics:
            metric.reset_state()
            metric.update_state(ys, xs)
            if name is not None:
                mlflow.log_metric(f"{name}_{metric.name}", metric.result().numpy())
            else:
                mlflow.log_metric(metric.name, metric.result().numpy())

    eval(train_ds, None)

    eval(val_ds, "val")

    eval(test_ds, "test")


# TODO: remove the following lines
# They are needed for now because a Tensorflow Execption occurs when python.exe closes
# This issue is already tracked: https://github.com/tensorflow/datasets/issues/5355
# For now it seems like I cannot do anything about it...
print("Successfull")
from time import sleep

sleep(5)
