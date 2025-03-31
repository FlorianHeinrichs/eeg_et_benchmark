import warnings
from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from experiments.setup import setup_experiment
from src.bmote.functions import discretize_data
from src.bmote.model import BMOTE
from src.constants import RECORD_DTYPES_PROCESSED, RECORD_NAMES_PROCESSED, ROOT_PATH
from src.metrics import Correlation, MeanEuclideanDistance, Precision
from src.tfdata.data import get_dataset
from src.tfdata.maps import map_to_butter_bandpass_filtered, map_to_notch_filtered

CURRENT_PATH = Path(__file__).parent

with setup_experiment(CURRENT_PATH) as setup:
    config = setup.config

    task = config.get("task", None)

    ## Load data
    # (DONT) correct baseline drift
    # (DONT) filter

    DISTANCE_TO_SCREEN = 0.600  # in m
    INTER_PUPILLARY_DISTANCE = 0.063  # in m
    RADIUS_OF_THE_EYE = 0.012  # in m
    C = 8.947368421052632  # micro Volt meter

    def correct_baseline_drift(samples):
        # Remove drift from EOG using a 20th degree polynomial
        for electrode in ["eeg_tp9", "eeg_af7", "eeg_af8", "eeg_tp10"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.RankWarning)
                y = np.polyfit(range(len(samples[electrode])), samples[electrode], 20)
            samples[electrode] = samples[electrode] - np.polyval(
                y, range(len(samples[electrode]))
            )

        return samples

    def discard_blinks(samples):
        # Discard samples with high blink probability
        for key in samples.keys():
            samples[key] = samples[key][samples["blink_probability"] < 0.1]
        return samples

    def to_xy(window):
        x = tf.stack(
            [
                window["eeg_tp9"][-1],
                window["eeg_af7"][-1],
                window["eeg_af8"][-1],
                window["eeg_tp10"][-1],
            ]
        )
        y = tf.stack(
            [
                window["stimulus_x"][-1],
                window["stimulus_y"][-1],
                window["gaze_x"][-1],
                window["gaze_y"][-1],
            ]
        )
        y = tf.atan(y / (DISTANCE_TO_SCREEN * 1000))

        return x, y

    get_dataset = partial(
        get_dataset,
        window_size=1,
        shift=1,
        shuffle=False,
        sample_maps=[
            partial(map_to_notch_filtered, freq=50),
            partial(map_to_butter_bandpass_filtered, lowcut=0.01, highcut=30),
            correct_baseline_drift,
        ],
        record_names=RECORD_NAMES_PROCESSED,
        record_dtypes=RECORD_DTYPES_PROCESSED,
        _to_xy=to_xy,
    )

    get_train_dataset = partial(
        get_dataset,
        sample_filters=[discard_blinks],
    )

    data_path = ROOT_PATH / config.get("data", {}).get("path", "./data/clean/csv/")

    # for every participant in the test dataset estimate the electrode positions and evaluate the model
    data_dir = data_path / "level-2-saccades" / "test"

    med = MeanEuclideanDistance(name="med")
    med_single = MeanEuclideanDistance(name="med")  # metric for one participant
    precision = Precision(name="precision")
    precision_single = Precision(name="precision")
    corr = Correlation(name="corr")
    corr_single = Correlation(name="corr")
    corr_x = Correlation(name="corr_x", index=0)
    corr_x_single = Correlation(name="corr_x", index=0)
    corr_y = Correlation(name="corr_y", index=1)
    corr_y_single = Correlation(name="corr_y", index=1)
    mea_angle_h = tf.keras.metrics.MeanAbsoluteError(name="mea_angle_h")
    mea_angle_h_single = tf.keras.metrics.MeanAbsoluteError(name="mea_angle_h")
    mea_angle_v = tf.keras.metrics.MeanAbsoluteError(name="mea_angle_v")
    mea_angle_v_single = tf.keras.metrics.MeanAbsoluteError(name="mea_angle_v")
    mean_visual_angle = tf.keras.metrics.Mean(name="mean_visual_angle")

    table = {
        "id": [],
        "missing_values": [],
        "missing_value_rate": [],
        "med": [],
        "precision": [],
        "corr": [],
        "corr_x": [],
        "corr_y": [],
        "mea_angle_h": [],
        "mea_angle_v": [],
        "mean_visual_angle": [],
    }

    for step, path in tqdm(
        enumerate(data_dir.iterdir()),
        desc="Participants",
        total=len(list(data_dir.iterdir())),
    ):
        if path.suffix != ".csv":
            continue

        ## Load Train data
        train_ds = get_train_dataset([path])

        train_data = []
        stimuli = []
        for x, y in tqdm(train_ds, desc=f"Loading train data {path.stem}"):
            train_data.append((x.numpy(), y.numpy()[2:]))
            stimuli.append(y.numpy()[:2])
        stimuli = np.array(stimuli)

        indices = np.flatnonzero(np.sum(np.abs(stimuli[1:] - stimuli[:-1]), axis=1))
        signal_list, theta_list = discretize_data(train_data, indices)

        ## Fit the model / Estimate the electrode positions
        model = BMOTE(
            np.array(
                [
                    [-83.19041614123581, -87.33163913595934, -0.0187472660237038],
                    [12.105926860025221, -49.47903430749682, 58.636256571557674],
                    [12.105926860025221, 49.47903430749682, 58.636256571557674],
                    [-83.19041614123581, 87.33163913595934, -0.0187472660237038],
                ]
            )
            * 0.001,
            INTER_PUPILLARY_DISTANCE,
            DISTANCE_TO_SCREEN,
            RADIUS_OF_THE_EYE,
            C,
        )

        if config.get("model", {}).get("p", None) is not None:
            model.p = np.array(config.get("model", {}).get("p"))
        else:
            model.fit(
                signal_list,
                theta_list,
                use_deltaV=config.get("model", {}).get("use_deltaV", False),
            )

        ## Evaluate the model on the test dataset
        test_path = data_dir.parent.parent / task / "test" / path.name

        test_ds = get_dataset([test_path])

        y_pred = []
        y_true = []
        gaze_pred = []
        gaze_true = []
        missing_values = 0
        for x, y in tqdm(test_ds, desc=f"Predicting {path.stem}"):
            pred = model.predict(x).astype(np.float32)
            
            # Only include values in the valid viewing bounding box
            pred_px = np.tan(pred) * DISTANCE_TO_SCREEN * 1000

            if np.abs(pred_px[0]) >= 220 or np.abs(pred_px[1]) >= 110:
                missing_values += 1
                continue
            # Convert angles to distances on the screen
            y_pred.append(pred_px)
            y_true.append(np.tan(y.numpy()[:2]) * DISTANCE_TO_SCREEN * 1000)
            
            # Save the gaze positions
            gaze_pred.append(pred * 180 / np.pi)
            gaze_true.append(y.numpy()[2:] * 180 / np.pi)

        if len(y_pred) == 0:
            # log nan to all metrics
            table["id"].append(path.stem)
            table["missing_values"].append(missing_values)
            table["missing_value_rate"].append(1)
            for metric in [
                med_single,
                precision_single,
                corr_single,
                corr_x_single,
                corr_y_single,
                mea_angle_h_single,
                mea_angle_v_single,
            ]:
                table[metric.name].append(np.nan)
            table["mean_visual_angle"].append(np.nan)
        else:

            y_pred = tf.stack(y_pred)
            y_true = tf.stack(y_true)

            gaze_pred = tf.stack(gaze_pred)
            gaze_true = tf.stack(gaze_true)

            table["id"].append(path.stem)
            table["missing_values"].append(missing_values)
            mlflow.log_metric("missing_values", missing_values, step=step)
            missing_value_rate = missing_values / (y_pred.shape[0] + missing_values)
            table["missing_value_rate"].append(missing_value_rate)
            mlflow.log_metric("missing_value_rate", missing_value_rate, step=step)
            for metric in [
                med_single,
                precision_single,
                corr_single,
                corr_x_single,
                corr_y_single,
            ]:
                metric.reset_state()
                metric.update_state(y_true, y_pred)

                res = metric.result().numpy()
                table[metric.name].append(res)
                mlflow.log_metric(metric.name, res, step=step)
            for metric in [mea_angle_h_single, mea_angle_v_single]:
                metric.reset_state()
                metric.update_state(gaze_true, gaze_pred)

                res = metric.result().numpy()
                table[metric.name].append(res)
                mlflow.log_metric(metric.name, res, step=step)

            for metric in [med, precision, corr, corr_x, corr_y]:
                metric.update_state(y_true, y_pred)
            for metric in [mea_angle_h, mea_angle_v]:
                metric.update_state(gaze_true, gaze_pred)

            # Calculate the mean visual angle
            a = tf.concat(
                [y_pred, tf.fill((y_pred.shape[0], 1), DISTANCE_TO_SCREEN * 1000)], axis=1
            )
            b = tf.concat(
                [y_true, tf.fill((y_true.shape[0], 1), DISTANCE_TO_SCREEN * 1000)], axis=1
            )

            visual_angle = tf.acos(
                tf.reduce_sum(a * b, axis=1) / (tf.norm(a, axis=1) * tf.norm(b, axis=1))
            ) * 180 / np.pi

            mlflow.log_metric(
                "mean_visual_angle", tf.reduce_mean(visual_angle).numpy(), step=step
            )
            table["mean_visual_angle"].append(tf.reduce_mean(visual_angle).numpy())

            mean_visual_angle.update_state(visual_angle)

    mlflow.log_table(table, "table.json")
    mlflow.log_metrics(
        {
            f"test_{metric.name}": metric.result().numpy()
            for metric in [
                med,
                precision,
                corr,
                corr_x,
                corr_y,
                mea_angle_h,
                mea_angle_v,
                mean_visual_angle,
            ]
        }
    )

# TODO: remove this call to end_run and the following lines
# It is needed for now because a Tensorflow Execption occurs when python.exe closes
# This issue is already tracked: https://github.com/tensorflow/datasets/issues/5355
# For now it seems like I cannot do anything about it...
print("Successfull")
from time import sleep

sleep(5)
