import tensorflow as tf

from src.fnn.convolution import FunctionalConvolution
from src.utils.dropblock import DropBlock1D

import tensorflow as tf
from src.fnn.convolution import FunctionalConvolution
from src.spatialcnn.layers import SpatialFilteringLayer

@tf.keras.utils.register_keras_serializable()
class Stem(tf.keras.layers.Layer):
    def __init__(self, pooling=True, **kwargs):
        super(Stem, self).__init__(**kwargs)
        self.pooling = pooling

    def build(self, input_shape):
        self.spatial_filtering = SpatialFilteringLayer(16)
        self.fconv = FunctionalConvolution(
            64, {"resolution": input_shape[1], "n_functions": 9, "basis_type": "Fourier"}, padding="SAME"
        )
        self.pool = tf.keras.layers.AveragePooling1D(2, 2)

        super(Stem, self).build(input_shape)

    def call(self, inputs):
        x = self.spatial_filtering(inputs)
        x = self.fconv(x)
        if self.pooling:
            x = self.pool(x)
        return x

@tf.keras.utils.register_keras_serializable() 
class FunctionalResBlock(tf.keras.layers.Layer):
    def __init__(
        self,
        filters,
        functional=True,
        options={},
        **kwargs
    ):
        super().__init__(**kwargs)
        self.n_filters = filters
        self.functional = functional

        # functional options
        self.basis_options = options.get("basis_options", {
            "resolution": 24,
            "n_functions": 6,
            "basis_type": "Legendre",
        })

        # standard options
        self.kernel_size = options.get("kernel_size", 9)

        self.activation = options.get("activation", tf.keras.activations.relu)
        self.use_second_conv = options.get("use_second_conv", True)
        self.use_dropblock = options.get("use_dropblock", False)
        self.block_keep_prob = options.get("block_keep_prob", 0.9)
        self.block_size = options.get("block_size", 9)

    def build(self, input_shape):
        self.fcnn = FunctionalConvolution(self.n_filters, self.basis_options, padding="SAME")
        self.cnn = tf.keras.layers.Conv1D(
            filters=self.n_filters, kernel_size=self.kernel_size, padding="SAME", use_bias=True
        )
        self.conv1d = tf.keras.layers.Conv1D(
            filters=self.n_filters, kernel_size=1, padding="SAME", use_bias=True
        )
        self.conv1d_shortcut = self.conv1d_shortcut = tf.keras.layers.Conv1D(
            filters=self.n_filters,
            kernel_size=1,
            use_bias=False,
            # Input and output "steps" stay the same because kernel size is 1
            # Thus no padding is needed
        )
        self.add = tf.keras.layers.Add()
        self.norm_1 = tf.keras.layers.BatchNormalization(axis=-1)
        self.norm_2 = tf.keras.layers.BatchNormalization(axis=-1)
        self.dropblock_1 = DropBlock1D(keep_prob=self.block_keep_prob, block_size=self.block_size)
        self.dropblock_2 = DropBlock1D(keep_prob=self.block_keep_prob, block_size=self.block_size)
        self.dropblock_3 = DropBlock1D(keep_prob=self.block_keep_prob, block_size=self.block_size)

    def call(self, inputs):
        if self.functional:
            x = self.fcnn(inputs)
        else:
            x = self.cnn(inputs)
        x = self.norm_1(x)
        if self.use_dropblock:
            x = self.dropblock_1(x)
        x = self.activation(x)

        if self.use_second_conv:
            x = self.conv1d(x)
            x = self.norm_2(x)
            if self.use_dropblock:
                x = self.dropblock_2(x)

        shortcut = self.conv1d_shortcut(inputs)
        x = self.add([x, shortcut])
        if self.use_dropblock:
            x = self.dropblock_3(x)
        x = self.activation(x)
        return x
