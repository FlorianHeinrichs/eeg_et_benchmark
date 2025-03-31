import copy
from functools import partial
from pathlib import Path
import warnings

import mlflow
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from experiments.data import load_dataset
from experiments.setup import setup_experiment
from experiments.templates import tune
from src.bmote.functions import discretize_data
from src.bmote.model import BMOTE
from src.constants import RECORD_DTYPES_PROCESSED, RECORD_NAMES_PROCESSED
from src.tfdata.maps import map_to_butter_bandpass_filtered, map_to_notch_filtered

CURRENT_PATH = Path(__file__).parent

with setup_experiment(CURRENT_PATH) as setup:
    config = setup.config

    # Tuning only takes place on the saccades 2 dataset
    config["task"] = "level-2-saccades"

    # We create and save a table for quick acces to all results
    table = {
        "C": [],
        "TP9Dist": [],
        "AF7Dist": [],
        "AF8Dist": [],
        "TP10Dist": [],
        "TP9ModelPower": [],
        "AF7ModelPower": [],
        "AF8ModelPower": [],
        "TP10ModelPower": [],
        "avgPowerDiff": [],
    }

    ## Load data
    # (DONT) correct baseline drift
    # (DONT) filter

    DISTANCE_TO_SCREEN = 0.600  # in m
    INTER_PUPILLARY_DISTANCE = 0.063  # in m
    RADIUS_OF_THE_EYE = 0.012  # in m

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

    _load_dataset = partial(
        load_dataset,
        window_size=1,
        shift=1,
        sample_maps=[
            partial(map_to_notch_filtered, freq=50),
            partial(map_to_butter_bandpass_filtered, lowcut=0.01, highcut=30),
            correct_baseline_drift,
        ],
        sample_filters=[discard_blinks],
        record_names=RECORD_NAMES_PROCESSED,
        record_dtypes=RECORD_DTYPES_PROCESSED,
        _to_xy=to_xy,
    )

    train_ds, train_ds_info = _load_dataset(
        config, "train", log_info=False, log_plot=False, shuffle=False
    )
    train_data = []
    stimuli = []
    for x, y in tqdm(
        train_ds, desc="Loading train data"
    ):  
        train_data.append((x.numpy(), y.numpy()[2:]))
        stimuli.append(y.numpy()[:2])
    stimuli = np.array(stimuli)

    indices = np.flatnonzero(np.sum(np.abs(stimuli[1:] - stimuli[:-1]), axis=1))
    signal_list, theta_list = discretize_data(train_data, indices)

    ## Calculate the power of the recorded voltages
    recordedV2 = []
    # We skip some data to speed up the process
    # This only minimally affects the results
    DATA_SKIP = 6
    for x, y in tqdm(train_data[::DATA_SKIP]):
        recordedV2.append(x**2)
    recordedPower = np.mean(np.array(recordedV2), axis=0)

    mlflow.log_param("recordedPower", recordedPower)

    def get_model(config, params):
        return BMOTE(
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
            params["C"],
        )

    def start_child_run(config, C):
        # Create a copy of the config to avoid modifying the original one
        config = copy.deepcopy(config)

        with mlflow.start_run(nested=True) as run:
            mlflow.set_tag("parent_run_id", setup.run.info.run_id)

            params = {
                # C is the constant I/4πσ, as explained in the paper with unit micro Volt meter
                # The value used in the paper is 25
                "C": C,
            }

            mlflow.log_params({f"tuning_{key}": value for key, value in params.items()})

            model = get_model(config, params)

            ## Calculate metrics

            # Calculate the difference in power between the predicted and the true voltages
            modelV2 = []
            for x, y in tqdm(train_data[::DATA_SKIP]):
                modelV2.append(
                    np.array([model.V_i(model.p[k], y[0], y[1]) ** 2 for k in range(4)])
                )
            modelPower = np.mean(np.array(modelV2), axis=0)

            # Calculate the average difference in power
            avgPowerDiff = np.mean(np.abs(modelPower - recordedPower))

            ## Estimate the electrode positions
            model.fit(signal_list, theta_list)

            # Save the model, i.e. save the numpy array of estimated electrode positions model.p
            mlflow.log_param("p", model.p)

            # Euclidian distance of fitted electrode positions to the initial ones
            electrodeDistance = np.linalg.norm(model.p - model.p_init, axis=1)
            
            metrics = {
                "TP9Dist": electrodeDistance[0],
                "AF7Dist": electrodeDistance[1],
                "AF8Dist": electrodeDistance[2],
                "TP10Dist": electrodeDistance[3],
                "TP9ModelPower": modelPower[0],
                "AF7ModelPower": modelPower[1],
                "AF8ModelPower": modelPower[2],
                "TP10ModelPower": modelPower[3],
                "avgPowerDiff": avgPowerDiff,
            }

            mlflow.log_metrics(metrics)

            metrics["C"] = C
            for key in table.keys():
                table[key].append(metrics[key])

    for C in tqdm(np.linspace(5, 10, 20)):
        start_child_run(config, C)

    # Save the table
    mlflow.log_table(table, "table.json")

# TODO: remove this call to end_run and the following lines
# It is needed for now because a Tensorflow Execption occurs when python.exe closes
# This issue is already tracked: https://github.com/tensorflow/datasets/issues/5355
# For now it seems like I cannot do anything about it...
print("Successfull")
from time import sleep

sleep(5)
