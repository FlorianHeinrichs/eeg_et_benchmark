from typing import Dict

import mlflow

from experiments.plot import log_ds_plot
from src.tfdata import get_dataset, get_ds_info
from src.constants import ROOT_PATH


def load_dataset(
    config: Dict,
    name: str,
    log_plot=True,
    log_info=True,
    _get_dataset=get_dataset,
    _get_ds_info=get_ds_info,
    **kwargs,
):
    ## Load dataset
    task = config.get("task", None)

    data_path = ROOT_PATH / config.get("data", {}).get("path", "./data/clean/csv/")

    paths = []
    data_dir = data_path / task / "test" if name == "test" else data_path / task / "train"

    for path in data_dir.iterdir():
        if path.suffix != ".csv":
            continue

        participant_no = path.name[1:4]
        if participant_no in config.get("data", {}).get("exclude", []):
            continue
        if participant_no in config.get("validation", {}).get("participants", []):
            if name == "train":
                continue
        else:
            if name == "validation":
                continue

        paths.append(path)

    kwargs.setdefault("window_size", config.get("model", {}).get("window_size", 128))
    kwargs.setdefault("shift", config.get(name, {}).get("shift", 4))

    ds = _get_dataset(
        paths,
        **kwargs,
    )

    ## Log dataset
    ds_info = None

    if log_info:
        ds_info = _get_ds_info(ds, path)

        input = mlflow.data.dataset.Dataset(
            source=mlflow.data.sources.LocalArtifactDatasetSource(""),
            digest=ds_info.get("digest"),
        )
        mlflow.log_input(input, context=name) 
        
        mlflow.log_dict(ds_info, f"{name}_ds_info.json")

    ## Log plot of data
    if log_plot:
        log_ds_plot(config, ds, f"{name}_ds_plot")

    return ds, ds_info
