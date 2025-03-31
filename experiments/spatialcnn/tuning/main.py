import copy
from functools import partial
from pathlib import Path

import mlflow

from experiments.data import load_dataset
from experiments.run import eval2, train
from experiments.setup import setup_experiment
from experiments.templates import tune
from src.spatialcnn import SpatialFilterCNN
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
        return SpatialFilterCNN(
            input_shape=(params["window_size"], 4),
            spatial_filtering=params["spatial_filtering"],
            equaly_sized=params["equaly_sized"],
            N_S=params["N_S"],
            N_1=params["N_1"],
            N_2=params["N_2"],
        )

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
                "window_size": trial.suggest_int("window_size", 128, 1024),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-1),
                "spatial_filtering": trial.suggest_categorical("spatial_filtering", [True, False]),
                "equaly_sized": trial.suggest_categorical("equaly_sized", [True, False]),
                "N_S": trial.suggest_int("N_S", 4, 64),
                "N_1": trial.suggest_int("N_1", 8, 128),
                "N_2": trial.suggest_int("N_2", 16, 256),
            }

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
