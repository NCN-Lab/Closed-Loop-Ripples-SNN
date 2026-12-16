"""
Files exchanged between the steps of the SpiNNaker deployment (spinnaker/main.py).

    prepare  (any machine: readers + torch)      ->  spinnaker/inputs/<session>.npz
    run      (machine connected to SpiNNaker)    ->  spinnaker/results/<model>_<session>.npz
    compare  (any machine)                       ->  scores, SpiNNaker vs PyTorch agreement, plots

Input file (``prepare_input``):
    up_ms, down_ms        UP / DOWN spike times (int, ms) = the ``spike_times`` of the SpikeSourceArray
    n_ms                  number of 1 ms timesteps (run duration)
    ripples_GT_s          (n, 2) annotated ripples, s from the start of the encoded segment (empty if none)
    online_detections_s   (n, 2) online (closed-loop) SNN detections, s (empty if none)
    lfp, lfp_fs           band-passed (100-250 Hz) detection channel, decimated to lfp_fs (for plots only)
    meta                  JSON: session, reader, data path, channel, start / duration, encoding parameters

Result file (``save_result``):
    out_spikes_ms         output-neuron spike times (ms) = detections
    lif1_*, lif2_*        hidden spikes (times + neuron ids), if recorded
    meta                  JSON: model, gain, threshold, refractory, input file, sPyNNaker version, ...
"""

import json
import os
import sys

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

SPINNAKER_DIR = os.path.join(ROOT_DIR, "spinnaker")
INPUTS_DIR = os.path.join(SPINNAKER_DIR, "inputs")
RESULTS_DIR = os.path.join(SPINNAKER_DIR, "results")

# Same UP/DOWN encoding as predict/ (SNN_Runner.prepare_data defaults)
ENCODING = dict(time_max=20.0, overlap=0.5, adapt_threshold=True, window_size=0.10, sample_ratio=0.25,
                scaling_factor=1.0, refractory=0.0003, bandpass=(100, 250), order=4)
LFP_FS = 3000  # Hz, sampling rate of the LFP kept in the input file for plotting


# --------------------------------------------------------------------- conversion
def binary_to_spike_times(spikes):
    """(n_ms, 2) binary UP/DOWN array -> ``[up_ms, down_ms]`` lists of int spike times (SpikeSourceArray format)."""
    spikes = np.asarray(spikes)
    return [np.flatnonzero(spikes[:, i] > 0).astype(int).tolist() for i in range(spikes.shape[1])]


def spike_times_to_binary(spike_times, n_ms):
    """Inverse of ``binary_to_spike_times``: ``[up_ms, down_ms]`` -> (n_ms, 2) binary float32 array."""
    spikes = np.zeros((n_ms, len(spike_times)), dtype=np.float32)
    for i, times in enumerate(spike_times):
        spikes[np.asarray(times, dtype=int), i] = 1
    return spikes


def _portable_path(path):
    """Path relative to the repository root when inside it (so files do not record local folders)."""
    path = os.path.abspath(str(path))
    try:
        rel = os.path.relpath(path, ROOT_DIR)
    except ValueError:  # other drive (Windows)
        return path
    return path if rel.startswith("..") else rel.replace(os.sep, "/")


def _intervals_s(samples, fs):
    """(n, 2) sample intervals (or None) -> (n, 2) float seconds."""
    if samples is None:
        return np.empty((0, 2))
    return np.asarray(samples, dtype=float).reshape(-1, 2) / fs


# -------------------------------------------------------------------------- input
def prepare_input(runner, data_path, session, seconds=None, channel=None, start_s=0.0, out_dir=INPUTS_DIR,
                  reader_kwargs=None, verbose=False):
    """
    Read a session, encode its detection channel into UP/DOWN spikes and save the SpiNNaker input file.

    The recording is read and encoded with ``runner.prepare_data`` (``predict.SNN_Runner.SNN_Ripples``), so the
    spikes are exactly those the PyTorch network sees in predict/ (notebook 04).

    Parameters
    ----------
    runner : predict.SNN_Runner.SNN_Ripples, created with the reader class of the data format
    data_path, session : folder with one subfolder per session, and the session name
    seconds : only encode this many seconds (None = whole session)
    channel : 1-indexed raw channel used for detection (None = reader default)
    start_s : start of the segment (s)
    out_dir : folder of the input file (``<out_dir>/<session>.npz``)

    Returns
    -------
    path of the saved file
    """
    data_kwargs = dict(reader_kwargs or {})
    if channel is not None:
        data_kwargs.update(channels=[channel - 1], channel_detection=channel - 1)
    fs0 = 30000
    numSamples = int(seconds * fs0) if seconds is not None else False
    encoding = {k: v for k, v in ENCODING.items()}
    runner.prepare_data(data_path=data_path, name=session, numSamples=numSamples, start=int(start_s * fs0),
                        verbose=verbose, **encoding, **data_kwargs)
    rec = runner.recording
    spikes = np.asarray(runner.spikes)
    up_ms, down_ms = binary_to_spike_times(spikes)

    # Filtered detection channel, decimated for plotting (the band is far below LFP_FS / 2)
    lfp = rec.filter_data(rec.data[:, rec.detection_idx], bandpass=ENCODING["bandpass"], order=ENCODING["order"])
    step = max(int(round(rec.fs / LFP_FS)), 1)
    lfp = np.asarray(lfp[::step], dtype=np.float32)

    meta = {
        "session": str(session),
        "reader": rec.__class__.__name__,
        "data_path": _portable_path(data_path),
        "channel_detection": int(rec.channel_detection),
        "channel_1indexed": int(rec.channel_detection) + 1,
        "start_s": float(start_s),
        "duration_s": float(spikes.shape[0] / rec.fs_spikes),
        "fs": float(rec.fs),
        "fs_spikes": float(rec.fs_spikes),
        "encoding": {k: list(v) if isinstance(v, tuple) else v for k, v in encoding.items()},
        "n_up": len(up_ms),
        "n_down": len(down_ms),
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{session}.npz")
    np.savez_compressed(
        path,
        up_ms=np.asarray(up_ms, dtype=np.int64),
        down_ms=np.asarray(down_ms, dtype=np.int64),
        n_ms=np.int64(spikes.shape[0]),
        ripples_GT_s=_intervals_s(rec.ripples_GT, rec.fs),
        online_detections_s=_intervals_s(getattr(rec, "snn_predicts", None), rec.fs),
        lfp=lfp,
        lfp_fs=np.float64(rec.fs / step),
        meta=json.dumps(meta),
    )
    print(f"SpiNNaker input saved to {_portable_path(path)}: {meta['duration_s']:.1f} s, "
          f"{len(up_ms)} UP / {len(down_ms)} DOWN spikes, {len(_intervals_s(rec.ripples_GT, rec.fs))} annotated ripples")
    return path


def load_input(path):
    """Load an input file into a dict (``spike_times`` = ``[up_ms, down_ms]`` lists, ``meta`` = dict)."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["n_ms"] = int(d["n_ms"])
    d["lfp_fs"] = float(d["lfp_fs"])
    d["spike_times"] = [d["up_ms"].tolist(), d["down_ms"].tolist()]
    d["path"] = os.path.abspath(path)
    return d


# ------------------------------------------------------------------------- result
def result_path(model, session, out_dir=RESULTS_DIR):
    return os.path.join(out_dir, f"{model}_{session}.npz")


def save_result(net, inp, out_dir=RESULTS_DIR):
    """Save the output (and hidden, if recorded) spikes of a finished ``Offline_Network`` run."""
    try:
        import spynnaker
        spynnaker_version = str(getattr(spynnaker, "__version__", "unknown"))
    except Exception:
        spynnaker_version = "unknown"
    duration_ms = int(net.duration_ms)
    meta = {
        "model": net.model, "gain": net.gain, "threshold": net.threshold, "refractory_ms": net.refractory_ms,
        "session": inp["meta"]["session"], "input": _portable_path(inp["path"]), "duration_ms": duration_ms,
        "spynnaker_version": spynnaker_version,
    }
    arrays = {"out_spikes_ms": np.asarray(net.out_spikes_ms, dtype=float), "meta": json.dumps(meta)}
    if net.hidden_spikes_ms is not None:
        for layer, trains in net.hidden_spikes_ms.items():
            arrays[f"{layer}_times_ms"] = np.concatenate(trains) if trains else np.empty(0)
            arrays[f"{layer}_ids"] = np.concatenate([np.full(len(t), i) for i, t in enumerate(trains)]) if trains else np.empty(0)
    os.makedirs(out_dir, exist_ok=True)
    path = result_path(net.model, inp["meta"]["session"], out_dir)
    np.savez_compressed(path, **arrays)
    print(f"SpiNNaker result saved to {_portable_path(path)}: {len(net.out_spikes_ms)} detections")
    return path


def load_result(path):
    """Load a result file into a dict (``meta`` = dict)."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d
