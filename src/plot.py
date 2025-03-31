import random

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colorbar import ColorbarBase
from scipy.fft import fft, fftfreq
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import gaussian
from tqdm import tqdm

from src.metrics import Correlation


def plot_smooth_predictions(model: tf.keras.Model, ds: tf.data.Dataset, task: str):
    if task not in ["level-1-smooth", "level-2-smooth"]:
        raise ValueError("Invalid task")

    batch_size = 512

    y_pred = []
    y_true = []
    for x, y in tqdm(ds.batch(batch_size)):
        y_pred.append(model.predict(x, batch_size=batch_size, verbose=0))
        y_true.append(y)

    y_pred = np.concatenate(y_pred, axis=0)
    y_true = np.concatenate(y_true, axis=0)

    recording_boundaries = np.arange(0, y_true.shape[0], y_true.shape[0]//12)

    fig_list = []
    axs_list = []
    for dim in [0, 1]:
        fig, axs = plt.subplots(4, 3, figsize=(24, 12))
        axs = axs.flatten()

        last_y_i = 0
        for ax_i, y_i in enumerate(recording_boundaries[1:]):
            axs[ax_i].plot(np.arange(last_y_i, y_i)/256, y_true[last_y_i:y_i, dim], label="True")
            axs[ax_i].plot(np.arange(last_y_i, y_i)/256, y_pred[last_y_i:y_i, dim], label="Pred")
            last_y_i = y_i

        if dim == 0:
            fig.suptitle("X-Axis")
        else:
            fig.suptitle("Y-Axis")

        fig.tight_layout()

        fig_list.append(fig)
        axs_list.append(axs)

    return fig_list, axs_list

def plot_smooth_predictions2(model: tf.keras.Model, ds: tf.data.Dataset, task: str):
    if task not in ["level-1-smooth", "level-2-smooth"]:
        raise ValueError("Invalid task")

    batch_size = 512

    y_pred = []
    y_true = []
    for x, y in tqdm(ds.batch(batch_size)):
        y_pred.append(model.predict(x, batch_size=batch_size, verbose=0))
        y_true.append(y)

    y_pred = np.concatenate(y_pred, axis=0)
    y_true = np.concatenate(y_true, axis=0)

    def plot_smooth_predictions(ax, y_pred, y_true, range_min, range_max, bin_size=10):
        # Binning
        # compute the abs difference to the center of each bin
        # find the argmin of the abs difference
        # this will give the bin index

        bin_centers = tf.linspace(
            range_min + bin_size / 2, range_max - bin_size / 2, (range_max - range_min) // bin_size
        )

        # We compute the bin index for every true sample
        # by computing for every sample the absolute difference to all bin centers
        # After that we get the bin index as the index with the smallest difference
        #
        # For this we first construct a matrix that repeats the y_true column vector to every column
        # And then a matrix that repeats the bin_centers row vector to every row
        bin_indices = tf.argmin(
            tf.abs(
                tf.repeat(tf.reshape(y_true, shape=(-1, 1)), bin_centers.shape[0], axis=1)
                - tf.repeat([bin_centers], y_true.shape[0], axis=0)
            ),
            axis=1,
        )

        bin_means = []
        bin_stds = []

        # Compute the bin means and standard deviations
        for i in range(bin_centers.shape[0]):
            indices = tf.where(tf.equal(bin_indices, i))
            bin_means.append(tf.reduce_mean(tf.gather(y_pred, indices)))
            bin_stds.append(tf.math.reduce_std(tf.gather(y_pred, indices)))

        # Create a line plot with the bin centers as x and the means as y
        # Also add error bars with the stds

        ax.errorbar(bin_centers, bin_means, yerr=bin_stds, fmt="o")

        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))

    plot_smooth_predictions(axs[0], y_pred[:, 0], y_true[:, 0], -220, 220)
    axs[0].set_title("X-Axis")

    plot_smooth_predictions(axs[1], y_pred[:, 1], y_true[:, 1], -110, 110)
    axs[1].set_title("Y-Axis")

    fig.suptitle(f"Bin Mean of Predictions vs True Value with Bin Std as Error Bars")

    return [fig], [axs]


def plot_level_1_smooth_predictions(model: tf.keras.Model, ds: tf.data.Dataset, task: str):
    if task != "level-1-smooth":
        raise ValueError("Invalid task")

    horizontal_data = {}
    vertical_data = {}

    for x, y in tqdm(ds.batch(256)):
        pred = model.predict(x, batch_size=256, verbose=0)
        for i in range(y.shape[0]):
            if y[i, 0] == 0:
                vertical_data.setdefault(y[i, 1].numpy(), []).append(pred[i])
            else:
                horizontal_data.setdefault(y[i, 0].numpy(), []).append(pred[i])

    def bin_data(data, n_bins, min_val, max_val):
        bins = [[] for _ in range(n_bins)]

        span = max_val - min_val

        for key in data:
            index = int(np.round((key - min_val) / (span / n_bins)))
            if index < 0 or index >= n_bins:
                continue
            bins[index] += data[key]

        mean_x = []
        mean_y = []
        std = []

        for bin in bins:
            if len(bin) > 0:
                bin_array = np.array(bin)
                mean_x.append(np.mean(bin_array[:, 0]))
                mean_y.append(np.mean(bin_array[:, 1]))
                std.append(np.std(bin_array))

        return mean_x, mean_y, std

    def plot_binned_data(ax, mean_x, mean_y, std, min_val, max_val, n_bins, direction="horizontal"):
        points = np.array([mean_x, mean_y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        lc = LineCollection(segments, cmap=plt.get_cmap("viridis"))
        lc.set_array(np.linspace(0, 1, len(segments)))
        lc.set_linewidth(2)

        if direction == "horizontal":
            points2 = np.array([np.linspace(min_val, max_val, n_bins), np.zeros(n_bins)]).T.reshape(
                -1, 1, 2
            )
        else:
            points2 = np.array([np.zeros(n_bins), np.linspace(min_val, max_val, n_bins)]).T.reshape(
                -1, 1, 2
            )
        segments2 = np.concatenate([points2[:-1], points2[1:]], axis=1)

        lc_true = LineCollection(segments2, cmap=plt.get_cmap("viridis"))
        lc_true.set_array(np.linspace(0, 1, len(segments2)))
        lc_true.set_linewidth(2)

        # Calculate the area in points^2 for the scatter plot
        dpi = plt.gcf().get_dpi()
        radius_in_pixels = np.array(std)  # Assuming std is the desired radius in pixels
        # The formula for the area found online is actually (radius_in_pixels / (dpi / 72)) ** 2
        # 2*np.pi and 2*r were empirically determined to get the correct area
        area_in_points_squared = 2 * np.pi * (2 * radius_in_pixels / (dpi / 72)) ** 2

        alpha = 0.02  # Alternative: 1/np.array(std)

        # Add scatter plot
        _ = ax.scatter(
            mean_x,
            mean_y,
            s=area_in_points_squared,
            alpha=alpha,
            c=np.linspace(0, 1, len(mean_x)),
            cmap="viridis",
        )

        ax.add_collection(lc)
        ax.add_collection(lc_true)
        ax.autoscale()
        ax.set_xlabel("Mean X")
        ax.set_ylabel("Mean Y")
        ax.set_title(direction)

    n_bins = 100

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))

    mean_x, mean_y, std = bin_data(horizontal_data, n_bins, -220, 220)
    plot_binned_data(axs[0], mean_x, mean_y, std, -220, 220, n_bins, "horizontal")

    mean_x, mean_y, std = bin_data(vertical_data, n_bins, -110, 110)
    plot_binned_data(axs[1], mean_x, mean_y, std, -110, 110, n_bins, "vertical")

    fig.suptitle("Line Plot of Mean X and Y Values in Each Bin with Gradient Color and Error Bars")

    return [fig], [axs]


def plot_level_2_smooth_predictions(
    model: tf.keras.Model, ds: tf.data.Dataset, task: str, metric=Correlation(), max_curves=np.inf
):
    """
    Note in the "best plot" the curve which **maximizes** the metric is plotted,
    in the "worst plot" the curve which **minimizes** the metric is plotted, etc.
    """

    if task != "level-2-smooth":
        raise ValueError("Invalid task")

    # The parameter max_curves is mainly for testing purposes
    def bin_data(ds, bin_size, max_curves):
        curves = [
            {
                "index": 0,
                "metric": 0,
                "mean_x": [],
                "mean_y": [],
                "target_x": [],
                "target_y": [],
                "std": [],
            }
        ]
        curve_i = 0

        # 64 ~ 0.25s
        for x, y in tqdm(ds.batch(bin_size, drop_remainder=True)):
            pred = model.predict(x, batch_size=bin_size, verbose=0)
            if tf.reduce_max(tf.norm(y[1:] - y[:-1], axis=1)) > 10:
                if curve_i >= max_curves:
                    break
                else:
                    # new curve
                    curve_i += 1
                    curves.append(
                        {
                            "index": 0,
                            "metric": 0,
                            "mean_x": [],
                            "mean_y": [],
                            "target_x": [],
                            "target_y": [],
                            "std": [],
                        }
                    )
                    metric.reset_state()
                    continue

            curves[curve_i]["mean_x"].append(tf.reduce_mean(pred[:, 0]))
            curves[curve_i]["mean_y"].append(tf.reduce_mean(pred[:, 1]))

            curves[curve_i]["target_x"].append(tf.reduce_mean(y[:, 0]))
            curves[curve_i]["target_y"].append(tf.reduce_mean(y[:, 1]))

            curves[curve_i]["std"].append(tf.math.reduce_std(pred[:, 1]))

            metric.update_state(y, pred)
            curves[curve_i]["metric"] = metric.result().numpy()

        return curves

    def plot_binned_data(ax, mean_x, mean_y, std=None, linestyle="solid", alpha=1):
        points = np.array([mean_x, mean_y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        lc = LineCollection(segments, cmap=plt.get_cmap("viridis"))
        lc.set_array(np.linspace(0, 1, len(segments)))
        lc.set_linewidth(2)
        lc.set_linestyle(linestyle)
        lc.set_alpha(alpha)

        if std is not None:
            # Calculate the area in points^2 for the scatter plot
            dpi = plt.gcf().get_dpi()
            radius_in_pixels = np.array(std)  # Assuming std is the desired radius in pixels
            # The formula for the area found online is actually (radius_in_pixels / (dpi / 72)) ** 2
            # 2*np.pi and 2*r were empirically determined to get the correct area
            area_in_points_squared = 2 * np.pi * (2 * radius_in_pixels / (dpi / 72)) ** 2

            alpha = 0.02  # Alternative: 1/np.array(std)

            # Add scatter plot
            _ = ax.scatter(
                mean_x,
                mean_y,
                s=area_in_points_squared,
                alpha=alpha,
                c=np.linspace(0, 1, len(mean_x)),
                cmap="viridis",
            )

        ax.add_collection(lc)
        ax.autoscale()
        ax.set_xlabel("Mean X")
        ax.set_ylabel("Mean Y")

    curves = bin_data(ds, bin_size=64, max_curves=max_curves)

    # sort curves by metric
    # in order to get the best, middle, worst, and random curves
    curves = sorted(curves, key=lambda x: x["metric"], reverse=True)

    best_curve = curves[0]
    middle_curve = curves[len(curves) // 2]
    worst_curve = curves[-1]

    # select a random curve between the second
    # and the second last curve that is not the middle one
    random.seed(42)
    indices = list(range(1, len(curves) - 1))
    indices.remove(len(curves) // 2)
    random_curve = curves[random.choice(indices)]

    fig, axs = plt.subplots(2, 2, figsize=(16, 16))
    axs = axs.flatten()
    for curve, label, i in zip(
        [best_curve, middle_curve, worst_curve, random_curve],
        ["Best", "Middle", "Worst", "Random"],
        range(4),
    ):
        plot_binned_data(axs[i], curve["mean_x"], curve["mean_y"], curve["std"])
        plot_binned_data(
            axs[i], curve["target_x"], curve["target_y"], linestyle="dashed", alpha=0.5
        )
        axs[i].set_title(f"{label} curve {curve['index']}, {metric.name}: {curve['metric']:.2f}")

    fig.suptitle(
        "Line Plot of Mean X and Y Values in Each Bin with Gradient Color and Circles showing the Standard Deviation"
    )

    return [fig], [axs]


def plot_saccades_predictions(model: tf.keras.Model, ds: tf.data.Dataset, task: str):
    if task not in ["level-1-saccades", "level-2-saccades"]:
        raise ValueError("Invalid task")

    grid_x = np.linspace(-220, 220, 14 + 1)
    grid_y = np.linspace(
        110, -110, 8 + 1
    )  # y is inverted, this way grid_y[0] is the top of the screen

    predictions = {}
    labels = {}

    # Predict the data
    for x, y in tqdm(ds.batch(256), desc="Making predictions for log_saccades_predictions_plot"):
        pred = model.predict(x, batch_size=256, verbose=0)

        pos = y.numpy()
        pos_x = pos[:, 0].reshape(-1, 1)
        pos_y = pos[:, 1].reshape(-1, 1)

        diff_x = np.abs(np.repeat(pos_x, len(grid_x), axis=1) - grid_x)
        indxs_x = np.argmin(diff_x, axis=1)
        grid_x[indxs_x]

        diff_y = np.abs(np.repeat(pos_y, len(grid_y), axis=1) - grid_y)
        indxs_y = np.argmin(diff_y, axis=1)
        grid_y[indxs_y]

        new_predictions = {}
        for p, gx, gy in zip(pred, grid_x[indxs_x], grid_y[indxs_y]):
            new_predictions[(gx, gy)] = new_predictions.get((gx, gy), []) + [p]

        for k, v in new_predictions.items():
            predictions[k] = predictions.get(k, []) + v

        new_labels = {}
        for p, gx, gy in zip(pos, grid_x[indxs_x], grid_y[indxs_y]):
            new_labels[(gx, gy)] = new_labels.get((gx, gy), []) + [p]

        for k, v in new_labels.items():
            labels[k] = labels.get(k, []) + v

    for k, v in predictions.items():
        predictions[k] = np.array(v)

    for k, v in labels.items():
        labels[k] = np.array(v)

    if task == "level-1-saccades":
        # level-1-sacades
        fig, axs = plt.subplots(2, 2, figsize=(27, 16))

        grid_indxs_list = [[(7, 0)], [(14, 4)], [(7, 8)], [(0, 4)]]
    else:
        # level-2-sacades
        fig, axs = plt.subplots(3, 2, figsize=(27, 24))

        grid_indxs_list = [
            [(14, 0), (14, 8), (0, 8), (0, 0), (7, 4)],
            [(7, 1), (13, 4), (7, 7), (1, 4)],
            [(9, 2), (14, 6), (5, 6), (0, 2)],
            [(11, 3), (12, 8), (3, 5), (2, 0)],
            [(12, 0), (11, 5), (2, 8), (3, 3)],
            [(14, 2), (9, 6), (0, 6), (5, 2)],
        ]

    def plot_saccades_predictions(ax, predictions, grid_indxs, grid_x, grid_y):
        data = {
            (grid_x[ix], grid_y[iy]): predictions[(grid_x[ix], grid_y[iy])] for ix, iy in grid_indxs
        }

        # colors = ["magenta", "green", "red", "blue", "yellow"]
        colors = ["blue", "red", "green", "magenta", "yellow"]

        # Plot the predictions
        # for i, (k, v) in enumerate(data.items()):
        #     boxplot_2d(v[:, 0], v[:, 1], ax, whis=1.5, show_outliers=False, color=colors[i])

        for i, (k, v) in enumerate(data.items()):
            ax.scatter(v[:, 0], v[:, 1], color=colors[i], label=f"Grid {i}", marker="x", alpha=0.2)

        # Plot the grid
        for k in predictions.keys():
            ax.scatter(k[0], k[1], color="white", s=80, edgecolors="black", linewidths=4)

        for i, (k, v) in enumerate(data.items()):
            ax.scatter(
                k[0],
                k[1],
                color=colors[i],
                s=80,
                label=f"Grid {i}",
                edgecolors="black",
                linewidths=2,
            )

    for i, ax in enumerate(axs.flat):
        # Set min and max x and y
        ax.set_xlim(-220 - 50, 220 + 50)
        ax.set_ylim(-110 - 50, 110 + 50)

        plot_saccades_predictions(ax, predictions, grid_indxs_list[i], grid_x, grid_y)

    return [fig], [axs]
