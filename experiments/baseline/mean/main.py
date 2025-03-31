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
    )

    train_ds, train_ds_info = load_dataset(config, "train")
    val_ds, val_ds_info = load_dataset(config, "validation")
    test_ds, test_ds_info = load_dataset(config, "test")

    ys = []
    for x, y in tqdm(train_ds.batch(10_000), desc="Calculating mean"):
        ys.append(y)
    ys = np.concatenate(ys)

    mean = tf.reduce_mean(ys, axis=0, keepdims=True)
    
    mlflow.log_params({"mean": mean.numpy()[0]})

    med = MeanEuclideanDistance(name="med")
    precision = Precision(name="precision")
    # corr = Correlation(name="corr")
    # corr_x = Correlation(name="corr_x", index=0)
    # corr_y = Correlation(name="corr_y", index=1)

    # metrics = [med, precision, corr, corr_x, corr_y]
    metrics = [med, precision]

    def eval(ds, name):
        ys = []
        for x, y in tqdm(ds.batch(10_000), desc=f"Evaluating {name}"):
            ys.append(y)
        ys = np.concatenate(ys)

        # repeat mean to match the shape of ys
        mean_repeated = tf.repeat(mean, ys.shape[0], axis=0)

        for metric in metrics:
            metric.reset_state()
            metric.update_state(ys, mean_repeated)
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
