import tensorflow as tf

from .layers import ResBlock, SpatialFilteringLayer


def SpatialFilterCNN(
    input_shape,
    outputs=2,
    output_activation="linear",
    spatial_filtering=True,
    equaly_sized=False,
    N_S=16,
    N_1=32,
    N_2=64,
    **kwargs,
):
    """
    This is the implementation of the CNN presented by Wolfgang Fuhl et al. in "One step closer to EEG based eye tracking"
    published in the Proceedings of the 2023 Symposium on Eye Tracking Research and Applications.
    The CNN is designed in such a way that the first convolutions act as a learnable spatial EEG filter.
    """

    layers = [tf.keras.Input(shape=input_shape)]

    if spatial_filtering:
        layers.append(SpatialFilteringLayer(N=N_S))

    layers.extend(
        [
            ResBlock(N=N_1, equaly_sized=equaly_sized),
            ResBlock(N=N_2, equaly_sized=equaly_sized),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dense(outputs, activation=output_activation),
        ]
    )

    return tf.keras.Sequential(layers)