import tensorflow as tf


@tf.keras.utils.register_keras_serializable()
class SpatialFilteringLayer(tf.keras.layers.Layer):
    def __init__(self, N, **kwargs):
        super(SpatialFilteringLayer, self).__init__(**kwargs)
        self.N = N

    def build(self, input_shape):
        self.conv1d = tf.keras.layers.Conv1D(
            filters=self.N,
            kernel_size=1,
            use_bias=True,
        )
        self.bn = tf.keras.layers.BatchNormalization(axis=-1)
        self.relu = tf.keras.layers.Activation(activation="relu")

        super(SpatialFilteringLayer, self).build(input_shape)

    def call(self, inputs):
        x = self.conv1d(inputs)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def get_config(self):
        config = super(SpatialFilteringLayer, self).get_config()
        config.update({"N": self.N})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@tf.keras.utils.register_keras_serializable()
class ResBlock(tf.keras.layers.Layer):
    def __init__(self, N, equaly_sized, **kwargs):
        super(ResBlock, self).__init__(**kwargs)
        self.N = N
        self.equaly_sized = equaly_sized

    def build(self, input_shape):
        self.conv1d_1 = tf.keras.layers.Conv1D(
            filters=self.N,
            kernel_size=9,
            padding="same", # padding is needed for the shortcut to work
            use_bias=True,
        )
        self.bn_1 = tf.keras.layers.BatchNormalization(axis=-1)
        self.relu_1 = tf.keras.layers.Activation(activation="relu")

        self.conv1d_2 = tf.keras.layers.Conv1D(
            filters=self.N,
            kernel_size=9 if self.equaly_sized else 1,
            padding="same", # padding is needed for the shortcut to work
            use_bias=True,
        )
        self.bn_2 = tf.keras.layers.BatchNormalization(axis=-1)

        self.conv1d_shortcut = tf.keras.layers.Conv1D(
            filters=int(self.N),
            kernel_size=1,
            use_bias=False,
            # trainable=False
        )
        self.add = tf.keras.layers.Add()
        self.relu_2 = tf.keras.layers.Activation(activation="relu")
        self.avg_pool = tf.keras.layers.AveragePooling1D(
            pool_size=2,
            strides=2,
        )  # param count only matches with the paper if strides=2

        super(ResBlock, self).build(input_shape)

    def call(self, inputs):
        x = self.conv1d_1(inputs)
        x = self.bn_1(x)
        x = self.relu_1(x)

        x = self.conv1d_2(x)
        x = self.bn_2(x)

        shortcut = self.conv1d_shortcut(inputs)
        x = self.add([x, shortcut])

        x = self.relu_2(x)
        x = self.avg_pool(x)

        return x

    def get_config(self):
        config = super(ResBlock, self).get_config()
        config.update({"N": self.N, "equaly_sized": self.equaly_sized})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
