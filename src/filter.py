from collections import deque
from scipy.signal import butter, iirnotch
import numpy as np
import tensorflow as tf

# The following is a tf adaptation of the code from
# https://www.samproell.io/posts/yarppg/yarppg-live-digital-filter/

class LiveFilter:
    """Base class for live filters.
    """
    def process(self, x):
        x = np.array(x)

        # do not process NaNs
        if np.isnan(x):
            return x

        return tf.constant(self._process(x), dtype="float32")

    def __call__(self, x):
        return self.process(x)

    def _process(self, x):
        raise NotImplementedError("Derived class must implement _process")
    
class LiveLFilter(LiveFilter):
    def __init__(self, b, a):
        """Initialize live filter based on difference equation.

        Args:
            b (array-like): numerator coefficients obtained from scipy.
            a (array-like): denominator coefficients obtained from scipy.
        """
        self.b = b
        self.a = a
        self._xs = deque([0] * len(b), maxlen=len(b))
        self._ys = deque([0] * (len(a) - 1), maxlen=len(a)-1)
        
    def _process(self, x):
        """Filter incoming data with standard difference equations.
        """
        self._xs.appendleft(x)
        y = np.dot(self.b, self._xs) - np.dot(self.a[1:], self._ys)
        y = y / self.a[0]
        self._ys.appendleft(y)

        return y

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

class LiveButterBandpassFilter(LiveLFilter):
    def __init__(self, lowcut, highcut, fs, order=5):
        b, a = butter_bandpass(lowcut, highcut, fs, order)

        super().__init__(b, a)

class LiveNotchFilter(LiveLFilter):
    def __init__(self, f0, Q, fs):
        b, a = iirnotch(f0, Q, fs)

        super().__init__(b, a)

class LiveEEGFilter(LiveFilter):
    def __init__(self, fs, lowcut=0.5, highcut=40, order=6, f0=50, Q=30):
        self.band_pass = LiveButterBandpassFilter(lowcut, highcut, fs, order)
        self.notch = LiveNotchFilter(f0, Q, fs)

    def _process(self, x):
        """Filter incoming data with standard difference equations.
        """
        y = self.band_pass(x)
        y = self.notch(y)

        return y