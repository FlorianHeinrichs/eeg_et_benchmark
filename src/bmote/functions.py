from functools import partial
from typing import List
import numpy as np


def discretize_data(data: List[np.ndarray], indices=None, agg_fun=partial(np.median, axis=0)):
    """
    Discretize the data into signal and gaze arrays.
    
    :param data: A list of tuples, where each tuple contains the gaze and signal data.
    :param indices: A list of indices at between which the data will be discretized.
        The default value is None. In this case indices will correspond to the indices at which the gaze data changed.
    :param agg_fun: The aggregation function used to turn each interval into a single value.
        The default is np.median(interval, axis=0).
    """

    ## Transform data into signal and gaze arrays
    signal = np.array([x for x, y in data])
    gaze = np.array([y for x, y in data])

    ## Transform arrays into lists of signals and thetas
    signal_list = []
    theta_list = []

    # Get indices at which the state changes
    if indices is None:
        indices = np.flatnonzero(np.sum(np.abs(gaze[1:] - gaze[:-1]), axis=1))
    last_index = 0

    for i in range(len(indices)):
        index = indices[i]

        # signal_list.append(signal[(last_index + index) // 2, :])
        signal_list.append(agg_fun(signal[last_index:index, :]))
        theta_list.append(agg_fun(gaze[last_index:index, :]))

        last_index = index

    signal_list = np.array(signal_list)
    theta_list = np.array(theta_list)

    return signal_list, theta_list