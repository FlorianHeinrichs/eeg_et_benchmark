import os
from pathlib import Path
from typing import Dict

import mlflow
import mlflow.entities
import tensorflow as tf
import yaml
from dotenv import load_dotenv

from src.autocommit import autocommit
from src.constants import ROOT_PATH


class Setup:
    def __init__(
        self,
        run: mlflow.ActiveRun,
        experiment: mlflow.entities.Experiment,
        config: Dict,
        commit_hash: str,
    ):
        self.run = run
        self.experiment = experiment
        self.config = config
        self.commit_hash = commit_hash

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception_value, exception_traceback):
        self.run.__exit__(exception_type, exception_value, exception_traceback)


def setup_experiment(path: Path, autocommit=True) -> Setup:
    ## Load config
    config = _load_config(path)

    ## Config GPUs
    # _config_gpus(config) # TODO: For now this is done in the main.py file as it was causing issues

    ## Login to databricks mlflow tracking server
    _login_to_mlflow()

    ## Set experiment
    experiment = _set_experiment(path)

    ## Start run
    run = mlflow.start_run(
        run_name=config.get("name"),
        description=config.get("description"),
        run_id=config.get("run", {}).get("id", None),  # If run_id is set, the run will be continued
    )

    ## Log config
    # We log from file instead of using the config dict
    # This will also include comments and preserve the formatting
    mlflow.log_artifact(path / "config.yaml")

    # Add task to tags
    task = config.get("task", None)
    if task is not None:
        mlflow.set_tag("task", config.get("task"))

    ## Autocommit
    commit_hash = None
    if autocommit:
        commit_hash = _autocommit(path, config, experiment, run)

    return Setup(run, experiment, config, commit_hash)


def _load_config(path: Path):
    with open(path / "config.yaml", "r") as file:
        config = yaml.safe_load(file)

    return config


def _config_gpus(config: Dict):
    # Find out how many GPUs are available and enable memory growth instead of grabbing all available vram
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if config.get("num_gpus", None) is not None:
        tf.config.experimental.set_visible_devices(gpus[: config.get("num_gpus")], "GPU")
    print(f"Number of GPUs Available:  {len(gpus)}")


def _login_to_mlflow():
    # Load MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD
    load_dotenv(".env.secret")

    # If no tracking uri is set, use databricks as tracking server and login
    if os.getenv("MLFLOW_TRACKING_URI") is None:
        # Set community cloud as default host
        if os.getenv("DATABRICKS_HOST") is None:
            os.environ["DATABRICKS_HOST"] = "https://community.cloud.databricks.com/"

        mlflow.login(interactive=False)
    else:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))


def _set_experiment(path: Path):
    experiment_name = "/" + Path(
        os.path.relpath(path, ROOT_PATH / "experiments")
    ).as_posix().replace("/", "-").replace("_", "-")

    return mlflow.set_experiment(experiment_name)


def _autocommit(
    path: Path,
    config: Dict,
    experiment: mlflow.entities.Experiment,
    run: mlflow.ActiveRun,
):
    file_paths = [ROOT_PATH / "src"]

    # Add all files "lying along the path to the experiment"
    # e.g. if the experiment is "experiments/something/interesting/main.py" than all files in
    # "experiments/", "experiments/something/" and "experiments/something/interesting/" will be added
    p = path / "main.py"
    while (p := p.parent) != ROOT_PATH:
        file_paths.extend(p.glob("*.*"))

    # Add all files specified in the config
    file_paths.extend(ROOT_PATH / path for path in config.get("autocommit", []))

    commit_hash = autocommit(
        file_paths,
        message=f"exp: {experiment.name} ({run.info.run_id})\n\n{config.get('description')}",
    )
    mlflow.set_tag("mlflow.source.git.commit", commit_hash)

    return commit_hash
