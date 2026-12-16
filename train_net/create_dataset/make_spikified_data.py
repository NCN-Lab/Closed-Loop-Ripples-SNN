"""
Step 1 of the dataset pipeline: band-pass, z-score and UP/DOWN spike-encode every loaded channel of
every session (1 ms resolution).

Outputs, in ``save_path`` (default ``create_dataset/data_spikified``), per session:
    <session>.npz              spikified (n_ms, n_channels, 2) int8 UP/DOWN spikes, gt (n_ripples, 2) ripple
                               [start, end] in ms, filtered (n_ms, n_channels) band-passed, z-scored signal
                               decimated to 1 kHz (same time base as the spikes)
    thresholds_<session>.json  encoding thresholds per channel
    config_<session>.json      the reader / encoding configuration used

Next steps: calc_ripple_power_top.py (channel ranking) and make_windows.py (training windows).
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import json

import numpy as np

from read_data.liset_lab_reader import Liset_Lab_Reader
from read_data.read_aux import list_session_folders, resolve_reader_kwargs

DEFAULT_SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_spikified")

DEFAULT_CONFIG_READER = {
    "downsample": False,
    "normalize": False,
    "numSamples": False,
    "start": 0,
    "verbose": False,
    "bandpass": (100, 250),
    "scale_data": False,
    "annotation_path": None,
}
DEFAULT_CONFIG_SPIKES = {
    "time_max": 20,
    "overlap": 0.5,
    "adapt_threshold": True,
    "window_size": 0.1,
    "sample_ratio": 0.25,
    "scaling_factor": 1,
    "refractory": 0.0003,
}


def make_spikes_data(DATA_PATH, CONFIG_READER=None, CONFIG_SPIKES=None, save_path=DEFAULT_SAVE_PATH,
                     sessions=None, reader=Liset_Lab_Reader, reader_kwargs=None):
    """
    Spike-encode every loaded channel of each session.

    Parameters
    ----------
    DATA_PATH : folder with one subfolder per session.
    CONFIG_READER : reader options (see DEFAULT_CONFIG_READER) plus "bandpass" (Hz, or None to skip filtering).
    CONFIG_SPIKES : encoding options passed to ``LFPs_Reader.encode_to_spikes`` (see DEFAULT_CONFIG_SPIKES).
    save_path : output folder.
    sessions : session names (default: every subfolder of DATA_PATH).
    reader : reader class (Liset_Lab_Reader for training, Zenodo_Reader for validation, ...).
    reader_kwargs : channel selection, as a dict or a callable ``session -> dict``.
        Default ``{"shank": 1}`` (the 8 channels of the first shank).
    """
    CONFIG_READER = {**DEFAULT_CONFIG_READER, **(CONFIG_READER or {})}
    CONFIG_SPIKES = {**DEFAULT_CONFIG_SPIKES, **(CONFIG_SPIKES or {})}
    if sessions is None:
        sessions = list_session_folders(DATA_PATH)
    if reader_kwargs is None:
        reader_kwargs = {"shank": 1}
    os.makedirs(save_path, exist_ok=True)

    bandpass = CONFIG_READER.get("bandpass")
    reader_options = {k: CONFIG_READER[k] for k in
                      ("downsample", "normalize", "numSamples", "start", "verbose", "scale_data", "annotation_path")}

    for session in sessions:
        print(f"Spikifying: {session}")
        kwargs = resolve_reader_kwargs(reader_kwargs, session)
        rec = reader(DATA_PATH, session, **reader_options, **kwargs)
        data, fs = rec.data, rec.fs

        factor = int(fs / 1000.0)  # spike train at 1 ms resolution
        n_ms = data.shape[0] // factor
        spikified = np.zeros((n_ms, data.shape[1], 2), dtype=np.int8)
        filtered = np.zeros((n_ms, data.shape[1]), dtype=np.float32)
        thresholds = {}
        for channel in range(data.shape[1]):
            signal = data[:, channel].astype(np.float64)
            if bandpass is not None:
                signal = rec.filter_data(signal, bandpass=bandpass, order=4)
            if not CONFIG_READER["normalize"]:
                # z-score the (filtered) signal; when normalize=True the reader already did it
                signal = (signal - np.mean(signal)) / np.std(signal)

            spk, thr = rec.encode_to_spikes(signal, fs, factor=factor, initial_value=None, filter=False,
                                            **CONFIG_SPIKES)
            filtered[:, channel] = signal[:n_ms * factor:factor]   # decimated to 1 kHz
            spikified[:, channel] = spk[:n_ms]
            thresholds[f"channel_{channel}"] = thr

        # Ripples [start, end] in ms (spike-train steps)
        ripples_ms = rec.ripples_GT // factor if rec.ripples_GT is not None else np.empty((0, 2), dtype=int)
        print(f"   spikified {spikified.shape}, filtered {filtered.shape}, {len(ripples_ms)} ripples "
              f"(raw columns {rec.channels})")

        np.savez(os.path.join(save_path, f"{session}.npz"), spikified=spikified, gt=ripples_ms, filtered=filtered)
        with open(os.path.join(save_path, f"thresholds_{session}.json"), "w") as f:
            json.dump(thresholds, f, default=float)
        with open(os.path.join(save_path, f"config_{session}.json"), "w") as f:
            json.dump({"CONFIG_READER": CONFIG_READER, "CONFIG_SPIKES": CONFIG_SPIKES,
                       "reader": reader.__name__, "channels": [int(c) for c in rec.channels]}, f, default=str)


if __name__ == "__main__":
    # Folder containing one subfolder per session (default: where data/download_liset_data.py downloads to)
    DATA_PATH = Liset_Lab_Reader.DEFAULT_DATA_PATH
    make_spikes_data(DATA_PATH, DEFAULT_CONFIG_READER, DEFAULT_CONFIG_SPIKES, DEFAULT_SAVE_PATH)
