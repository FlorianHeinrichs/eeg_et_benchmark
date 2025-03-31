from pathlib import Path

ROOT_PATH = Path(__file__).parent.parent

RECORD_NAMES = [
    "timestamp",
    "eeg_tp9",
    "eeg_af7",
    "eeg_af8",
    "eeg_tp10",
    "state",
    "quality",
    "gaze_x",
    "gaze_y",
    "stimulus_x",
    "stimulus_y",
]

RECORD_DTYPES = [
    "f4",
    "f4",
    "f4",
    "f4",
    "f4",
    "S16",
    "f4",
    "f4",
    "f4",
    "f4",
    "f4",
]

RECORD_NAMES_PROCESSED = RECORD_NAMES + [
    "blink_probability",
    "offset_gaze_x",
    "offset_gaze_y",
    "shifted_stimulus_x",
    "shifted_stimulus_y",
    "gaze_stimulus_agreement",
    "max_filt_voltage",
]

RECORD_DTYPES_PROCESSED = RECORD_DTYPES + [
    "f4",
    "f4",
    "f4",
    "f4",
    "f4",
    "f4",
    "f4",
]
