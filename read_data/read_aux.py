import numpy as np
import math
import matplotlib.pyplot as plt
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import pandas as pd
from scipy.signal import butter, filtfilt

    

def _read_ripples_csv(file_path, fs=None):
    """
    Parse a ``ripples.csv`` file into an (n_events, 2) array of start/end times in SECONDS.

    Two flavours exist in the data we use:
      - figshare (Liset lab) files with a ``ripIni ripMiddle ripEnd type shank`` header,
        whose values are SAMPLE indices at the recording rate -> divided by ``fs``.
      - older training copies with a ``Var1,Var2`` header (or no header at all),
        whose two columns are already in seconds.
    """
    # Separator may be a comma or whitespace depending on the file
    df = pd.read_csv(file_path, sep=r"[,\s]+", engine="python")
    columns = [str(c).strip() for c in df.columns]
    df.columns = columns

    if {"ripIni", "ripEnd"}.issubset(columns):
        if fs is None:
            raise ValueError(f"{file_path} stores events in samples (ripIni/ripEnd); 'fs' is needed to convert them to seconds.")
        return df[["ripIni", "ripEnd"]].to_numpy(dtype=float) / float(fs)

    # If the "header" is actually numeric, the file has no header: read it again without one
    try:
        float(columns[0])
        df = pd.read_csv(file_path, sep=r"[,\s]+", engine="python", header=None)
    except ValueError:
        pass

    if df.shape[1] < 2:
        raise ValueError(f"{file_path} needs at least two columns (start, end).")
    return df.iloc[:, :2].to_numpy(dtype=float)  # already in seconds


def load_ripple_times(path, fs=None, verbose=False):
    """
    Load ripple start and end times from an annotation folder.

    Looks for, in order (inside ``path`` and then inside ``path/events``):
        1. ripples.csv                    (samples or seconds, see ``_read_ripples_csv``)
        2. events_selected_manually.txt   (two columns, seconds)

    Parameters
    ----------
    path : str
        Folder containing the annotation file(s).
    fs : float, optional
        Sampling rate of the recording. Only needed when ``ripples.csv`` stores sample indices.
    verbose : bool
        Print which file was used / why nothing was found.

    Returns
    -------
    np.ndarray of shape (n_events, 2) with start/end times in SECONDS (float), or None.
    """
    for folder in (path, os.path.join(path, "events")):
        # --- ripples.csv ---
        ripples_file_path = os.path.join(folder, "ripples.csv")
        if os.path.exists(ripples_file_path):
            try:
                events = _read_ripples_csv(ripples_file_path, fs=fs)
                if verbose:
                    print(f"Loaded {len(events)} events from {ripples_file_path}")
                return events
            except Exception as e:
                if verbose:
                    print(f"Could not parse {ripples_file_path}: {e}")

        # --- events_selected_manually.txt (seconds; read as float to keep sub-second precision) ---
        txt_file_path = os.path.join(folder, "events_selected_manually.txt")
        if os.path.exists(txt_file_path):
            try:
                events = np.loadtxt(txt_file_path, dtype=float, ndmin=2)
                if verbose:
                    print(f"Loaded {len(events)} events from {txt_file_path}")
                return events[:, :2]
            except Exception as e:
                if verbose:
                    print(f"Could not read {txt_file_path}: {e}")

    if verbose:
        print(
            f"No valid ripple file found in '{path}'. "
            "Expected 'ripples.csv' or 'events_selected_manually.txt'."
        )

    return None


def read_channel_map(path):
    """
    Read a channel map into a DataFrame with one row per mapped channel, in map order.

    Two on-disk formats are supported (both use 1-indexed channel numbers):
      - ``mapsCh.csv`` (Liset lab): space separated, header ``chMap shMap shType``.
        ``chMap`` is the 1-indexed column in the .dat file, ``shMap`` the shank.
      - ``channel_map.csv`` (Zenodo / default_channel_map.csv): comma separated, header
        ``OE_channel,channel_name,shank,channel_type``.

    Returns
    -------
    pandas.DataFrame with columns:
        channel  (int)  1-indexed channel number as written in the file
        name     (str)  channel name (e.g. "CH25"); "CH<channel>" when the file has none
        shank    (float) shank number, NaN for non-LFP rows
        type     (str)  "LFP" or the type given in the file (e.g. "Sensor")
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Channel map not found: {path}")

    df = pd.read_csv(path, sep=r"[,\s]+", engine="python")
    df.columns = [str(c).strip() for c in df.columns]

    if "chMap" in df.columns:  # mapsCh.csv
        out = pd.DataFrame({
            "channel": df["chMap"].astype(int),
            "shank": df["shMap"].astype(float) if "shMap" in df.columns else np.nan,
            "type": "LFP",
        })
        out["name"] = ["CH%d" % c for c in out["channel"]]
    elif "OE_channel" in df.columns:  # channel_map.csv
        out = pd.DataFrame({
            "channel": df["OE_channel"].astype(int),
            "name": df["channel_name"].astype(str) if "channel_name" in df.columns else ["CH%d" % c for c in df["OE_channel"]],
            "shank": pd.to_numeric(df["shank"], errors="coerce") if "shank" in df.columns else np.nan,
            "type": df["channel_type"].astype(str) if "channel_type" in df.columns else "LFP",
        })
    else:
        raise ValueError(f"Unrecognised channel map format in {path} (expected 'chMap' or 'OE_channel' columns).")

    return out[["channel", "name", "shank", "type"]].reset_index(drop=True)


def ttl_to_events(ttl_signal, fs, invert=False, verbose=True):
    """
    Convert a TTL trace into (n_events, 2) [rising, falling] edge times in SECONDS.

    The threshold is the midpoint between the trace min and max. When the trace starts high or
    ends high the number of rising and falling edges differs and the edges are paired up
    (same logic used to build events_SNN.txt in the Zenodo export).

    Parameters
    ----------
    ttl_signal : 1D array, the TTL channel.
    fs : float, sampling rate of ``ttl_signal``.
    invert : bool, swap rising/falling edges (active-low TTL).
    """
    ttl_signal = np.asarray(ttl_signal, dtype=np.float64)
    threshold = (ttl_signal.max() + ttl_signal.min()) / 2
    ttl_binary = ttl_signal > threshold
    edges = np.diff(ttl_binary.astype(int))
    rising_edges = np.where(edges == 1)[0]
    falling_edges = np.where(edges == -1)[0]

    if len(falling_edges) != len(rising_edges):
        if len(rising_edges) > len(falling_edges):
            # Signal ends high: close the last pulse 1 ms later
            if verbose:
                print("⚠️ More rising than falling edges, appending a falling edge...")
            falling_edges = np.append(falling_edges, rising_edges[-1] + int(0.001 * fs))
        else:
            # Signal starts high: drop the first falling edge
            if verbose:
                print("⚠️ More falling than rising edges, trimming...")
            min_len = min(len(falling_edges), len(rising_edges))
            rising_edges = rising_edges[0:min_len]
            falling_edges = falling_edges[1:min_len + 1]

    if invert:
        rising_edges, falling_edges = falling_edges, rising_edges

    return np.column_stack((rising_edges, falling_edges)) / fs

def RAW2ORDERED(data, channels, num_channels_raw = 43):
    """
    Reorganizes raw data into an ordered format based on the specified channels.

    Parameters:
    - data (numpy.ndarray): The raw data to be reorganized.
    - channels (list): A list of channel IDs to be included in the ordered data. (Use to be the channels of the shank)
    - num_channels_raw (int): The total number of channels in the raw data. Default is 43.

    Returns:
    - ordered (numpy.ndarray): A NumPy array containing the ordered data, where each column represents 
    a channel and each row represents a sample.
    """

    num_channels = len(channels)
    channel_len = int(data.shape[0]/num_channels_raw)
    ordered = np.zeros((channel_len, num_channels))

    for i, chan in enumerate(channels):
        channel_indices = np.arange(chan, int(data.shape[0]), num_channels_raw, dtype=int)
        ordered[:,i] = data[channel_indices]

    return ordered

def bandpass_filter(signal, bandpass, fs, order=4):
    """
    Apply a Butterworth bandpass filter.

    Parameters
    ----------
    signal : ndarray
        Input signal. Can be:
        - 1D: (n_samples,)
        - 2D: (n_samples, n_channels)
        Filtering is always performed along the first dimension (axis=0).
    bandpass : tuple
        (low_cutoff, high_cutoff) in Hz.
    fs : float
        Sampling frequency in Hz.
    order : int, optional
        Butterworth filter order (default: 4).

    Returns
    -------
    ndarray
        Filtered signal with the same shape as the input.
    """
    signal = np.asarray(signal)

    low_cutoff, high_cutoff = bandpass
    nyquist = fs / 2.0

    low = low_cutoff / nyquist
    high = high_cutoff / nyquist

    b, a = butter(order, [low, high], btype="band")

    return filtfilt(b, a, signal, axis=0)

def z_score_normalization(data):
    channels = range(np.shape(data)[1])

    for channel in channels:
        # Since data is in float16 type, we make it smaller to avoid overflows
        # and then we restore it.
        # Mean and std use float64 to have enough space
        # Then we convert the data back to float16
        dmax = np.amax(data[:, channel])
        m = np.mean(data[:, channel] / dmax, dtype='float64') * dmax
        s = np.std(data[:, channel] / dmax, dtype='float64') * dmax
        s = 1 if s == 0 else s # If std == 0, change it to 1, so data-mean = 0
        data[:, channel] = ((data[:, channel] - m) / s).astype('float16')

    return data

def downsample_data(data, fs, downsampled_fs):

    # Dowsampling
    if fs > downsampled_fs:
        downsampled_pts = np.linspace(0, data.shape[0]-1, int(np.round(data.shape[0]/fs*downsampled_fs))).astype(int)
        downsampled_data = data[downsampled_pts, :]
    # Upsampling
    elif fs < downsampled_fs:
        print("Original sampling rate below downsample frequency!")
        return None
    elif fs == downsampled_fs:
        print("Original sampling rate is the same as downsample frequency!")
        return data

    # Change from int16 to float16 if necessary
    # int16 ranges from -32,768 to 32,767
    # float16 has ±65,504, with precision up to 0.0000000596046
    if downsampled_data.dtype != 'float16':
        downsampled_data = np.array(downsampled_data, dtype="float16")

    return downsampled_data

def list_session_folders(data_path):
    """Names of the session subfolders of ``data_path`` (files such as sessions.csv / README are skipped)."""
    return sorted(d for d in os.listdir(data_path)
                  if os.path.isdir(os.path.join(data_path, d)) and not d.startswith((".", "__")))


def resolve_reader_kwargs(reader_kwargs, session):
    """``reader_kwargs`` may be a dict (same for every session) or a callable ``session -> dict``."""
    if reader_kwargs is None:
        return {}
    return dict(reader_kwargs(session)) if callable(reader_kwargs) else dict(reader_kwargs)
