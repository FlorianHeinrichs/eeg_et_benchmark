from scipy.signal import butter, sosfiltfilt

## Notch filter

def map_to_notch_filtered(samples, fs=256, freq=50, Q=30):
    def notch_filter(data, fs, freq=50, Q=30):
        nyq = 0.5 * fs
        f0 = freq / nyq
        sos = butter(2, [f0 - 1 / Q, f0 + 1 / Q], btype="bandstop", output="sos")
        # The sosfiltfilt function applies the filter to the input data in a forward-backward manner.
        # This ensures zero phase distortion and doubles the order of the filter.
        y = sosfiltfilt(sos, data)
        return y

    for electrode in ["eeg_tp9", "eeg_af7", "eeg_af8", "eeg_tp10"]:
        samples[electrode] = notch_filter(samples[electrode], fs, freq, Q)

    return samples


## Bandpass filter

# This butterworth bandpass filter is based on the stackoverflow answer by user13107
# with sosfilt replaced by sosfiltfilt to eliminate the phase delay:
# https://stackoverflow.com/questions/12093594/how-to-implement-band-pass-butterworth-filter-with-scipy-signal-butter
def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        sos = butter(order, [low, high], analog=False, btype="band", output="sos")
        return sos

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    sos = butter_bandpass(lowcut, highcut, fs, order=order)
    # The sosfiltfilt function applies the filter to the input data in a forward-backward manner.
    # This ensures zero phase distortion and doubles the order of the filter.
    y = sosfiltfilt(sos, data)
    return y

def map_to_butter_bandpass_filtered(samples, fs=256, lowcut=0.5, highcut=40, order=3):
    for electrode in ["eeg_tp9", "eeg_af7", "eeg_af8", "eeg_tp10"]:
        samples[electrode] = butter_bandpass_filter(samples[electrode], lowcut, highcut, fs, order)

    return samples


## Lowpass filter

def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    sos = butter(order, normal_cutoff, btype="low", analog=False, output="sos")
    return sos

def butter_lowpass_filter(data, cutoff, fs, order=5):
    sos = butter_lowpass(cutoff, fs, order=order)
    # The sosfiltfilt function applies the filter to the input data in a forward-backward manner.
    # This ensures zero phase distortion and doubles the order of the filter.
    y = sosfiltfilt(sos, data)
    return y

def map_to_lowpass_filtered(samples, fs=256, cutoff=40, order=3):
    for electrode in ["eeg_tp9", "eeg_af7", "eeg_af8", "eeg_tp10"]:
        samples[electrode] = butter_lowpass_filter(samples[electrode], cutoff, fs, order)

    return samples
