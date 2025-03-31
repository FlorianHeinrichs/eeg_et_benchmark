import copy
import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional

import mlflow
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm

from src.metrics import Correlation, FirstDifferenceCosineDistance, MeanEuclideanDistance, Precision


def _compile(config: Dict, model: tf.keras.Model, eval=False):
    # Make a deep copy of the config to avoid changing the original config
    config = copy.deepcopy(config)

    compile_params = config.get("model", {}).get(
        "compile_params", {"loss": "mse", "metrics": ["med", "precision"]}
    )

    # Replace special strings by custom metrics
    # e.g. "med" by MeanEuclidianDistance and "precision" by Precision
    string_to_metric = {
        "med": MeanEuclideanDistance(name="med"),
        "precision": Precision(name="precision"),
        "fdcd128": FirstDifferenceCosineDistance(lag_start=128, lag_end=129, name="fdcd128"),
        "fdcd128-256": FirstDifferenceCosineDistance(
            lag_start=128, lag_end=256, name="fdcd128-256"
        ),
        "corr": Correlation(name="corr"),
        "corr_x": Correlation(name="corr_x", index=0),
        "corr_y": Correlation(name="corr_y", index=1),
    }
    if "metrics" in compile_params:
        if eval:
            compile_params["metrics"] = compile_params.get(
                "eval_metrics", compile_params["metrics"]
            )

        compile_params.pop("eval_metrics", None)

        compile_params["metrics"] = [
            string_to_metric.get(metric, metric) for metric in compile_params["metrics"]
        ]

    optimizer_params = config.get("model", {}).get("optimizer_params", {"learning_rate": 0.001})
    learning_rate = optimizer_params.get("learning_rate")

    if type(learning_rate) == dict:
        optimizer_params["learning_rate"] = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=learning_rate["initial"],
            decay_steps=learning_rate["decay_steps"],
            decay_rate=learning_rate["decay_rate"],
        )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(**optimizer_params),
        **compile_params,
    )


def _fit(
    config: Dict,
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset = None,
):
    mlflow.tensorflow.autolog(
        log_datasets=False,
        log_input_examples=True,
        **config.get("train", {}).get("autolog", {}),
    )

    model.fit(
        train_ds,
        epochs=config.get("train", {}).get("epochs", 10),
        validation_data=val_ds,
        validation_steps=config.get("validation", {}).get("steps", None),
        **config.get("train", {}).get("fit_params", {}),
    )


def train(
    config: Dict,
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset = None,
    _compile=_compile,
    _fit=_fit,
):
    if config.get("run", {}).get("id", None) is not None and not config.get("run", {}).get(
        "train_model", True
    ):
        print("Skipping training.")
        return

    ## Compile model
    _compile(config, model)

    ## Train model
    train_ds = train_ds.batch(
        config.get("train", {}).get("batch_size", 64), drop_remainder=True
    ).prefetch(tf.data.AUTOTUNE)

    if val_ds is not None:
        val_ds = val_ds.batch(
            # TODO: drop_remainder is just temporary. It is needed for some metrics to work. Remove it when fixed
            config.get("validation", {}).get("batch_size", 64),
            drop_remainder=True,
        ).prefetch(tf.data.AUTOTUNE)

    _fit(config, model, train_ds, val_ds)


def eval(config: Dict, predict: Callable[[List[np.ndarray]], Optional[np.ndarray]], path: Path):
    """
    Evaluate the model on the test data and log the Mean Euclidean Distance and Precision,
    as well as detailed results for each snippet.

    Args:
        config: The configuration of the experiment
        predict:
            The prediction function. It gets a window from the test data and returns the prediction or None.
            None predictions are ignored in the evaluation. This can be used, for example, when the window is not complete yet.
        path: The path to the test data
    """

    y_true = []
    y_pred = []

    window = []

    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        rows = list(reader)

        table = {
            "Snippet": [],
            "MED": [],
            "Precision": [],
            "MAE_x": [],
            "MAE_y": [],
            "Precision_x": [],
            "Precision_y": [],
        }

        rec_info = rows[0][:3] + rows[0][8:9]
        rec_start_idx = 0
        for row in tqdm(rows + [], desc="Evaluating model"):
            # If the recording changes, reset the window
            if row == [] or rec_info != (row[:3] + row[8:9]):
                yt = np.array(y_true[rec_start_idx:])
                yp = np.array(y_pred[rec_start_idx:])

                med = np.mean(np.linalg.norm(yt - yp, axis=1))  # mean euclidean distance
                precision = np.mean(np.linalg.norm(yp[:-1] - (yp[1:] + yt[:-1] - yt[1:]), axis=1))

                mae_x, mae_y = mean_absolute_error(yt, yp, multioutput="raw_values")

                precision_x, precision_y = mean_absolute_error(
                    yp[:-1], yp[1:] + (yt[:-1] - yt[1:]), multioutput="raw_values"
                )

                index = len(y_pred)

                snippet = rec_info + [f"{rec_start_idx}-{index}"]
                snippet = " ".join(snippet)

                table["Snippet"].append(snippet)
                table["Precision"].append(precision)
                table["MED"].append(med)
                table["MAE_x"].append(mae_x)
                table["MAE_y"].append(mae_y)
                table["Precision_x"].append(precision_x)
                table["Precision_y"].append(precision_y)

                rec_start_idx = index + 1
                window = []

            if row == []:
                continue

            rec_info = row[:3] + row[8:9]

            x = np.array(row[4:8], dtype=float)
            y = np.array(row[-2:], dtype=float)

            window.append(x)
            pred = predict(window)

            if pred is not None:
                y_true.append(y)
                y_pred.append(pred)

    mlflow.log_table(table, "detailed_eval_results.json")

    yt = np.array(y_true)
    yp = np.array(y_pred)

    med = np.mean(np.linalg.norm(yt - yp, axis=1))  # mean euclidean distance
    precision = np.mean(np.linalg.norm(yp[:-1] - (yp[1:] + yt[:-1] - yt[1:]), axis=1))

    mae_x, mae_y = mean_absolute_error(yt, yp, multioutput="raw_values")

    precision_x, precision_y = mean_absolute_error(
        yp[:-1], yp[1:] + (yt[:-1] - yt[1:]), multioutput="raw_values"
    )

    mlflow.log_metric("test_med", med)
    mlflow.log_metric("test_precision", precision)

    mlflow.log_metric("test_mae_x", mae_x)
    mlflow.log_metric("test_mae_y", mae_y)

    mlflow.log_metric("test_precision_x", precision_x)
    mlflow.log_metric("test_precision_y", precision_y)

    # TODO: create helpfull plots and save them in mlflow


def eval2(config: Dict, model: tf.keras.Model, test_ds: tf.data.Dataset, batch_size: int = 64):
    if config.get("run", {}).get("id", None) is not None and not config.get("run", {}).get(
        "eval_model", True
    ):
        print("Skipping evaluation.")
        return {}

    _compile(config, model, eval=True)

    # Evaluate results in different results on GPU and CPU
    # See: https://github.com/keras-team/keras/issues/19403
    # We thus evaluate the model manually
    # TODO: drop_remainder is just temporary. It is needed for some metrics to work. Remove it when fixed
    # model.evaluate(test_ds.batch(batch_size, drop_remainder=True))

    # TODO: this is just temporary. For some reason model.metrics is empty
    string_to_metric = {
        "med": MeanEuclideanDistance(name="med"),
        "precision": Precision(name="precision"),
        "fdcd128": FirstDifferenceCosineDistance(lag_start=128, lag_end=129, name="fdcd128"),
        "fdcd128-256": FirstDifferenceCosineDistance(
            lag_start=128, lag_end=256, name="fdcd128-256"
        ),
        "corr": Correlation(name="corr"),
        "corr_x": Correlation(name="corr_x", index=0),
        "corr_y": Correlation(name="corr_y", index=1),
    }
    metrics = []
    for metric_string in config.get("model", {}).get("compile_params", {}).get("eval_metrics", []):
        if (metric := string_to_metric.get(metric_string, None)) is not None:
            metrics.append(metric)

    # Manually run the evaluation
    for x, y in tqdm(test_ds.batch(batch_size, drop_remainder=True), desc="Evaluating model"):
        y_pred = model.predict(x, batch_size=batch_size, verbose=0) # This runs on the CPU
        # y_pred = model.predict_on_batch(x) # This runs on the GPU (will yield the same results as evaluate())
        # model.compute_metrics(x, y, y_pred, sample_weight=tf.ones_like(y, dtype=tf.float32))
        for metric in metrics:
            metric.update_state(y, y_pred)
    # results = model.get_metrics_result()
    results = {metric.name: metric.result().numpy() for metric in metrics}

    # Log results but append test_ behind every metric name
    mlflow.log_metrics({f"test_{key}": value for key, value in results.items()})

    # Log predictions and targets of one batch
    x, y_true = list(test_ds.batch(64).take(1))[0]
    y_pred = model.predict(x)  # predict returns a numpy array
    mlflow.log_table(
        {"y_true": y_true.numpy().tolist(), "y_pred": y_pred.tolist()},
        "model/prediction_example.json",
    )

    return results
