import datetime
import hashlib
import os
from pathlib import Path

import tensorflow as tf
from tqdm import tqdm

from src.constants import ROOT_PATH


def get_ds_info(ds: tf.data.Dataset, path: Path):
    # Initialize the hash object
    hash_object = hashlib.md5(usedforsecurity=False)

    total_samples = 0
    # Note: batching is only done for performance reasons
    for x, y in tqdm(ds.batch(128).prefetch(buffer_size=tf.data.AUTOTUNE)):
        # Update hash object
        hash_object.update(x)
        hash_object.update(y)

        total_samples += len(y)

    # Get the time of last modification
    mod_time_data = os.path.getmtime(ROOT_PATH / path)
    mod_time_data = datetime.datetime.fromtimestamp(
        mod_time_data
    ).strftime("%Y-%m-%d %H:%M:%S")

    try:
        mod_time_cache = os.path.getmtime(ROOT_PATH / path.parent / "cache.index")
        mod_time_cache = datetime.datetime.fromtimestamp(
            mod_time_cache
        ).strftime("%Y-%m-%d %H:%M:%S")
    except FileNotFoundError:
        mod_time_cache = None

    create_time_data = os.path.getctime(ROOT_PATH / path)
    create_time_data = datetime.datetime.fromtimestamp(
        create_time_data
    ).strftime("%Y-%m-%d %H:%M:%S")

    try:
        create_time_cache = os.path.getctime(ROOT_PATH / path.parent / "cache.index")
        create_time_cache = datetime.datetime.fromtimestamp(
            create_time_cache
        ).strftime("%Y-%m-%d %H:%M:%S")
    except FileNotFoundError:
        create_time_cache = None

    return {
        # If calculating the hash is to expensive you can also use: ds.fingerprint
        "digest": hash_object.hexdigest(),
        "element_spec": str(ds.element_spec),
        "total_samples": total_samples,
        "path": path.as_posix(),
        "mod_time_data": mod_time_data,
        "mod_time_cache": mod_time_cache,
        "create_time_data": create_time_data,
        "create_time_cache": create_time_cache,
    }