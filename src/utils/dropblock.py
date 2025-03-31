# This code is taken from: https://github.com/DHZS/tf-dropblock/blob/master/nets/dropblock.py (MIT License)
# DropBlock1D was added to the original code

# Author: An Jiaoyang
# =============================

import tensorflow as tf
from tensorflow.python.keras import backend as K


def _bernoulli(shape, mean):
    return tf.nn.relu(
        tf.sign(mean - tf.random.uniform(shape, minval=0, maxval=1, dtype=tf.float32))
    )


class DropBlock1D(tf.keras.layers.Layer):
    def __init__(self, keep_prob, block_size, scale=True, **kwargs):
        super(DropBlock1D, self).__init__(**kwargs)
        self.keep_prob = float(keep_prob) if isinstance(keep_prob, int) else keep_prob
        self.block_size = int(block_size)
        self.scale = tf.constant(scale, dtype=tf.bool) if isinstance(scale, bool) else scale

    def compute_output_shape(self, input_shape):
        return input_shape

    def build(self, input_shape):
        assert len(input_shape) == 3
        _, self.w, self.channel = input_shape
        # pad the mask
        p1 = (self.block_size - 1) // 2
        p0 = (self.block_size - 1) - p1
        self.padding = tf.constant([[0, 0], [p0, p1], [0, 0]])
        self.set_keep_prob()
        super(DropBlock1D, self).build(input_shape)

    def call(self, inputs, training=None, **kwargs):
        if training is None:
            training = K.learning_phase()
        
        if training == 1 or self.keep_prob == 1:
            output = inputs
        else:
            mask = self._create_mask(tf.shape(inputs))
            output = inputs * mask
            if self.scale:
                output = output * tf.cast(tf.size(mask), tf.float32) / tf.reduce_sum(mask)
        return output

    def set_keep_prob(self, keep_prob=None):
        """This method only supports Eager Execution"""
        if keep_prob is not None:
            self.keep_prob = keep_prob
        w = tf.cast(self.w, tf.float32)
        self.gamma = (1.0 - self.keep_prob) * w / self.block_size / (w - self.block_size + 1)

    def _create_mask(self, input_shape):
        sampling_mask_shape = tf.stack([input_shape[0], self.w - self.block_size + 1, self.channel])
        mask = _bernoulli(sampling_mask_shape, self.gamma)
        mask = tf.pad(mask, self.padding)
        mask = tf.nn.max_pool(mask, [1, self.block_size, 1], [1, 1, 1], "SAME")
        mask = 1 - mask
        return mask
