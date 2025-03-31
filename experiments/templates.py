from functools import partial
from pathlib import Path
import pickle

import mlflow
import optuna

from experiments.data import load_dataset
from experiments.plot import log_predictions_plot
from experiments.run import eval2, train


def tune(
    setup,
    config,
    get_model,
    objective,
    load_dataset=load_dataset,
    train=train,
    eval=eval2,
    log_predictions_plot=log_predictions_plot,
    results_path=None
):
    if results_path is None:
        results_path = Path(__file__).parents[1] / 'results'

    ## HYPERPARAMETER OPTIMIZATION

    # Ensure the directory to save and load the study exists
    run_path = results_path / str(setup.run.info.run_id)
    run_path.mkdir(parents=True, exist_ok=True)

    # Load the sampler if it exists
    sampler_path = run_path / "sampler.pkl"
    if sampler_path.exists():
        print("Using the restored sampler.")
        restored_sampler = pickle.load(open(sampler_path, "rb"))
    else:
        restored_sampler = optuna.samplers.TPESampler(seed=42)

    # Initialize the Optuna study
    study = optuna.create_study(
        direction=config.get("tuning").get("direction", "minimize"),
        study_name=setup.run.info.run_id,
        storage=f"sqlite:////{run_path.as_posix()}/study.db",
        load_if_exists=True,
        sampler=restored_sampler,
    )

    # Execute the hyperparameter optimization trials.
    study.optimize(partial(objective, config=config), n_trials=config.get("tuning").get("n_trials"))

    # Save/Overwrite the sampler with pickle to be loaded later.
    with open(sampler_path, "wb") as fout:
        pickle.dump(study.sampler, fout)

    mlflow.log_params(study.best_params)
    mlflow.log_metric(f"best_{config.get('tuning').get('metric')}", study.best_value)
    mlflow.set_tag("best_trial_number", str(study.best_trial.number))
    mlflow.set_tag("best_run_id", str(study.best_trial.user_attrs.get("run_id")))

    ## TRAIN AND EVALUATE THE BEST MODEL

    # Train the best model
    params = study.best_params

    config.setdefault("model", {})["window_size"] = params["window_size"]
    config.setdefault("model", {}).setdefault("optimizer_params", {})["learning_rate"] = params[
        "learning_rate"
    ]

    train_ds, train_ds_info = load_dataset(config, "train")

    val_ds, val_ds_info = load_dataset(config, "validation")

    # Don't shuffle the test dataset, as we need to keep the order for the Precision metric
    test_ds, test_ds_info = load_dataset(config, "test", shuffle=False)

    model = get_model(config, params)

    train(config, model, train_ds, val_ds)

    # Note: the batch_size must be greater than the lag for the FirstDifferenceCosineDistance metric
    eval(config, model, test_ds, batch_size=512)

    # Log the best model
    log_predictions_plot(config, model, test_ds)
