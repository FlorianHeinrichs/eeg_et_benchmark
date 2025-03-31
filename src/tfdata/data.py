from pathlib import Path
from typing import List

import numpy as np
import tensorflow as tf

from src.constants import RECORD_DTYPES, RECORD_NAMES


def _load_file(filepath: str, record_names: List[str], record_dtypes: List[str]) -> tuple:
    data = np.loadtxt(
        filepath,
        delimiter=",",
        unpack=True,
        skiprows=1,
        dtype={
            "names": record_names,
            "formats": record_dtypes,
        },
    )

    return dict(zip(record_names, data))


def _to_xy(window: tf.Tensor) -> tuple:
    # Only keep the eeg channels in X (i.e. dont include quality and state)
    X = tf.stack(
        [window["eeg_tp9"], window["eeg_af7"], window["eeg_af8"], window["eeg_tp10"]],
        axis=1,
    )

    # Only use Stimuli_x, Stimuli_y as y (i.e. dont include Gaze_x, Gaze_y)
    y = tf.stack([window["stimulus_x"][-1], window["stimulus_y"][-1]])

    return X, y


def get_dataset(
    paths: List[Path],
    window_size=128,
    shift=4,
    shuffle=True,
    seed=42,
    sample_maps=[],
    window_maps=[],
    window_filters=[],
    record_names=RECORD_NAMES,
    record_dtypes=RECORD_DTYPES,
    _to_xy=_to_xy,
    **kwargs,
) -> tf.data.Dataset:
    """
    Create a dataset of (overlapping) windows from the specified files.

    Note: This method does not batch the data. Batching has to be done on the "outside".
    This is because there are enough use cases where we want the unbatched dataset (get_info, plotting, etc.)
    and the batch_size is not always the same (e.g. plotting 16 samples vs training with a batch_size of 128)

    Args:
        paths (List[Path]): List of paths to the files to load.
        window_size (int, optional): Size of the window. Defaults to 128.
        shift (int, optional): Shift between windows. Defaults to 4.
        shuffle (bool, optional): Whether to shuffle the dataset. Defaults to True.
        seed (int, optional): Seed for the random number generator. Defaults to 42.
        sample_maps (list, optional):
            List of functions to apply to the samples. Defaults to [].
            The signature of all sample_map functions is: (samples) -> samples, where samples is a dict with the features as keys.
        window_maps (list, optional):
            List of functions to apply to the windows. Defaults to [].
            The signature of all window_map functions is: (window) -> window, where window is a dict with the features as keys.
        window_filters (list, optional):
            List of functions to filter the windows. Defaults to [].
            The signature of all window_filter functions is: (window) -> bool, where window is a dict with the features as keys.
        record_names (list, optional): Names of the records in the csv file.
            Defaults to ["timestamp", "eeg_tp9", "eeg_af7", "eeg_af8", "eeg_tp10", "state", "quality", "gaze_x", "gaze_y", "stimulus_x", "stimulus_y"].
        record_dtypes (list, optional): Data types of the records in the csv file.
            Defaults to ["f4", "f4", "f4", "f4", "f4", "S16", "f4", "f4", "f4", "f4", "f4"].
        _to_xy (function, optional):
            Function to convert a window to X, y.
            Defaults to X being the EEG channels and y being the Stimuli_x, Stimuli_y.
    """

    # Initialize the dict that will hold all samples for all features
    all_samples = {}
    n_all_samples = 0
    # Create a tensor of window start indices
    window_start_indices = tf.constant([], dtype=tf.int32)

    for path in paths:
        if path.suffix != ".csv":
            continue

        samples = _load_file(path.as_posix(), record_names, record_dtypes)
        # Get number of samples in the first column (all columns have the same length)
        n_samples = next(map(len, samples.values()))

        # Prohibit windows that are larger than the number of samples in one recording
        if window_size > n_samples:
            raise ValueError(
                f"Window size ({window_size}) is larger than the number of samples ({n_samples})."
            )

        # Apply transformations to the samples
        for sample_map in sample_maps:
            samples = sample_map(samples)

        for name in samples.keys():
            # Concatenate all samples along the first axis
            if name in all_samples:
                all_samples[name] = tf.concat(
                    [all_samples[name], samples[name]], axis=0
                )
            else:
                all_samples[name] = samples[name]
            
        range_start = n_all_samples
        range_len = n_samples - (window_size - 1)

        window_start_indices = tf.concat(
            [
                window_start_indices,
                tf.range(range_start, range_start + range_len, shift),
            ],
            axis=0,
        )

        n_all_samples += n_samples

    ds = tf.data.Dataset.from_tensor_slices(window_start_indices)
    if shuffle:
        ds = ds.shuffle(
            buffer_size=window_start_indices.shape[0],
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def idx_to_window(idx: int) -> tuple:
        indices = tf.range(idx, idx + window_size)

        # We use ensure_shape s.t. the dimensions of the resulting dataset
        # are known at graph construction time
        return {
            name: tf.ensure_shape(tf.gather(samples, indices), [window_size])
            for name, samples in all_samples.items()
        }

    ds = ds.map(idx_to_window, num_parallel_calls=tf.data.AUTOTUNE)
    for window_map in window_maps:
        ds = ds.map(window_map, num_parallel_calls=tf.data.AUTOTUNE)
    for window_filter in window_filters:
        ds = ds.filter(window_filter)
    ds = ds.map(_to_xy, num_parallel_calls=tf.data.AUTOTUNE)

    return ds