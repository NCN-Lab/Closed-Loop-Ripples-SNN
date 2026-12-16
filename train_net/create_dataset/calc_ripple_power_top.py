"""
Computes, per recording session, the ripple-band (100-250 Hz) power of every loaded channel and caches
the result (used by make_windows.py to pick the top-power channels, and the 4 kHz power traces used to
place the label at the ripple power peak).

Outputs, in ``save_path`` (default ``create_dataset/data_spikified``):
    ripple_power_results.csv        one row per session: mean power of each loaded channel, best channel
    <session>_ripple_power.npz      key "ripple_power": (n_samples at 4 kHz, n_channels) power traces

Re-run with ``recalculate=True`` to refresh the cache.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import numpy as np
import pandas as pd
from read_data.liset_lab_reader import Liset_Lab_Reader
from read_data import ripple_band_power
from read_data.read_aux import list_session_folders, resolve_reader_kwargs

DEFAULT_SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_spikified")
POWER_FS = 4000  # Hz, rate of the cached power traces


def calculate_ripple_power(DATA_PATH, recalculate=False, save_path=DEFAULT_SAVE_PATH, sessions=None,
                           reader=Liset_Lab_Reader, reader_kwargs=None, verbose=False):
    """
    Parameters
    ----------
    DATA_PATH : folder with one subfolder per session.
    recalculate : recompute even if ``ripple_power_results.csv`` exists in ``save_path``.
    save_path : where the CSV and the per-session power traces are written.
    sessions : session names (default: every subfolder of DATA_PATH).
    reader : reader class (Liset_Lab_Reader, Zenodo_Reader, ...).
    reader_kwargs : dict, or callable ``session -> dict``, passed to the reader. Default ``{"shank": 1}``.
        Must select the same channels as used in make_spikified_data.py.

    Returns
    -------
    pandas.DataFrame with one row per session.
    """
    os.makedirs(save_path, exist_ok=True)
    csv_file = os.path.join(save_path, "ripple_power_results.csv")
    if os.path.exists(csv_file) and not recalculate:
        print(f"Ripple power results already exist at {csv_file}. Skipping calculation.")
        return pd.read_csv(csv_file)

    if sessions is None:
        sessions = list_session_folders(DATA_PATH)
    if reader_kwargs is None:
        reader_kwargs = {"shank": 1}

    results = []
    for session in sessions:
        print(f"Ripple power: {session}")
        rec = reader(DATA_PATH, session, downsample=POWER_FS, normalize=False, verbose=verbose,
                     **resolve_reader_kwargs(reader_kwargs, session))
        data, fs = rec.data, rec.fs

        # Mean power per channel -> channel ranking
        _, power_per_channel = ripple_band_power.find_max_ripple_channel(
            data, fs, bandpass=(100, 250), smooth_ms=5, log_power=False, zscore=False, top=1)
        best = int(np.argmax(power_per_channel))  # column of rec.data with the highest power
        results.append({
            "dataset": session,
            **{i: power for i, power in enumerate(power_per_channel)},
            "best_channel": best,
            "best_channel_power": power_per_channel[best],
        })

        # Full power traces (used to label windows at the ripple power peak)
        power_all = np.empty(data.shape, dtype=np.float32)
        for ch in range(data.shape[1]):
            power_all[:, ch] = ripple_band_power.ripple_band_power_trace(
                data[:, ch], fs, bandpass=(100, 250), smooth_ms=5, log_power=False, zscore=False)
        np.savez(os.path.join(save_path, f"{session}_ripple_power.npz"), ripple_power=power_all)

    pd.DataFrame(results).to_csv(csv_file, index=False)
    return pd.read_csv(csv_file)  # same column types as when the cache is reused


if __name__ == "__main__":
    # Folder containing one subfolder per session (default: where data/download_liset_data.py downloads to)
    DATA_PATH = Liset_Lab_Reader.DEFAULT_DATA_PATH
    calculate_ripple_power(DATA_PATH)
