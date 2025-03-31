import tensorflow as tf


class MeanEuclideanDistance(tf.keras.metrics.MeanMetricWrapper):
    def __init__(self, name="MeanEuclideanDistance", **kwargs):

        @tf.keras.utils.register_keras_serializable()
        def euclidian_distance(y_true, y_pred):
            return tf.norm(y_true - y_pred, axis=-1)

        super().__init__(euclidian_distance, name, tf.float32)


class LaggedPrecision(tf.keras.metrics.MeanMetricWrapper):
    """
    This metric calculates the precision of the model.
    WARNING: Results only make sense if the batches are ordered in time (i.e. the dataset cannot be shuffled)!
    """

    def __init__(self, lag=20, name="Precision", **kwargs):

        @tf.keras.utils.register_keras_serializable()
        def precision(y_true, y_pred):
            return tf.norm((y_pred[:-lag] - y_pred[lag:]) - (y_true[:-lag] - y_true[lag:]), axis=-1)

        super().__init__(precision, name, tf.float32)


class Precision(LaggedPrecision):
    def __init__(self, name="Precision", **kwargs):
        super().__init__(lag=1, name=name, **kwargs)


class FirstDifferenceCosineDistance(tf.keras.metrics.MeanMetricWrapper):
    """
    TODO: update docstring to match the new implementation with two lag parameters
    This metric calculates the cosine distance between the first difference of the true and predicted values with a lag.
    WARNING: Results only make sense if the batches are ordered in "time" (i.e. the dataset cannot be shuffled)!
    Also note that the batch size has to be > lag. Using a bigger batch sizes will result in more samples being used for the calculation,
    since "lag"-number of samples are discarded from every batch.

    TODO: Properly include this example in the explanation
    Example:
    filter = tf.reshape(tf.concat([tf.ones((1, 5,)), tf.zeros((1, 5)), -tf.reverse(tf.eye(5), axis=[0])], axis=0), [7, 1, 1, 5])
    input = tf.reshape(y, [1, 1, -1, 2])

    tf.squeeze(tf.nn.convolution(input, filter, padding="VALID", data_format="NCHW"), axis=0)
    """

    def __init__(self, lag_start=128, lag_end=256, name="FirstDifferenceCosineDistance", **kwargs):

        total_lags = lag_end - lag_start
        diff_mat = tf.reshape(
            tf.concat(
                [
                    tf.ones((1, total_lags)),
                    tf.zeros((lag_start - 1, total_lags)),
                    -tf.reverse(tf.eye(total_lags), axis=[0]),
                ],
                axis=0,
            ),
            [lag_start + total_lags, 1, 1, total_lags],
        )

        @tf.keras.utils.register_keras_serializable()
        def precision(y_true, y_pred):  # TODO: rename
            # TODO: explain this and the convolutions
            y_true = tf.reshape(y_true, [1, 1, -1, 2])
            y_pred = tf.reshape(y_pred, [1, 1, -1, 2])

            a = tf.squeeze(
                tf.nn.convolution(y_true, diff_mat, padding="VALID", data_format="NCHW"), axis=0
            )  # y_true[:-lag] - y_true[lag:]
            b = tf.squeeze(
                tf.nn.convolution(y_pred, diff_mat, padding="VALID", data_format="NCHW"), axis=0
            )  # y_pred[:-lag] - y_pred[lag:]

            # The edge cases where a or b are zero are handled as follows:
            # No movement but predicting movement (a = 0, b =/= 0) -> res 0
            # Solution: Set a to b where a = 0
            # No movement and predicting no movement (a = 0, b = 0) -> res 1
            # Solution: Dont normalize when a = 0 and b = 0
            # Movement but predicting no movement (a =/= 0, b = 0) -> res 2
            # Solution: Set b to -a where b = 0

            a = tf.where(a == 0, b, a)
            b = tf.where(b == 0, -a, b)

            # Now there should only be zeros in a and b, when a AND b are zero
            a = tf.where(a == 0, 1.0, a)
            b = tf.where(b == 0, 1.0, b)

            a = a / tf.norm(a, axis=-1, keepdims=True)
            b = b / tf.norm(b, axis=-1, keepdims=True)

            # 1 - (a*b) / (|a|*|b|) = 1 - cos(alpha) = cosine distance
            cos_distances = 1 - tf.einsum("ijk,ijk->ij", a, b)
            return tf.reduce_mean(cos_distances, axis=0)

        super().__init__(precision, name, tf.float32)


class Correlation(tf.keras.metrics.Metric):
    """
    TODO: Mention that this (for now) only works with tensors of shape [batch_size, 2]
    TODO: Explain that index is the index of the correlation coefficient to return
    if index is None, the mean of all correlation coefficients is returned
    """

    def __init__(self, name="Correlation", index=None, **kwargs):
        super().__init__(name=name, **kwargs)

        self.index = index
        
        self.mean_yt = self.add_weight(name="mean_yt", shape=[2], initializer="zeros")
        self.mean_ytyt = self.add_weight(name="mean_ytyt", shape=[2], initializer="zeros")
        self.mean_yp = self.add_weight(name="mean_yp", shape=[2], initializer="zeros")
        self.mean_ypyp = self.add_weight(name="mean_ypyp", shape=[2], initializer="zeros")
        self.mean_ytyp = self.add_weight(name="mean_ytyp", shape=[2], initializer="zeros")

        self.count = self.add_weight(name="count", shape=(), initializer="zeros", dtype=tf.int32)

    def update_state(self, y_true, y_pred, sample_weight=None):
        count = tf.cast(self.count, tf.float32)
        total_count = count + tf.cast(tf.shape(y_true)[0], tf.float32)

        self.mean_yt.assign(self.mean_yt * (count / total_count) + tf.reduce_sum(y_true, axis=0) / total_count)
        self.mean_ytyt.assign(self.mean_ytyt * (count / total_count) + tf.reduce_sum(y_true**2, axis=0) / total_count)
        self.mean_yp.assign(self.mean_yp * (count / total_count) + tf.reduce_sum(y_pred, axis=0) / total_count)
        self.mean_ypyp.assign(self.mean_ypyp * (count / total_count) + tf.reduce_sum(y_pred**2, axis=0) / total_count)
        self.mean_ytyp.assign(self.mean_ytyp * (count / total_count) + tf.reduce_sum(y_true * y_pred, axis=0) / total_count)

        self.count.assign_add(tf.shape(y_true)[0])

    def result(self):
        cov = self.mean_ytyp - self.mean_yt * self.mean_yp
        std_yt = tf.sqrt(tf.math.maximum(self.mean_ytyt - self.mean_yt**2, 1e-4)) # Prevent division by zero
        std_yp = tf.sqrt(tf.math.maximum(self.mean_ypyp - self.mean_yp**2, 1e-4)) 

        corr = cov / (std_yt * std_yp)
        
        if self.index is None:
            return tf.reduce_mean(corr)
        else:
            return corr[self.index]
        
    def reset_state(self):
        self.mean_yt.assign(tf.zeros_like(self.mean_yt))
        self.mean_ypyp.assign(tf.zeros_like(self.mean_ypyp))
        self.mean_yp.assign(tf.zeros_like(self.mean_yp))
        self.mean_ytyt.assign(tf.zeros_like(self.mean_ytyt))
        self.mean_ytyp.assign(tf.zeros_like(self.mean_ytyp))
        self.count.assign(0)
