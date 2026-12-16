"""
Compare SpiNNaker detections with the annotations and with the PyTorch network on the same input file.

* ``pytorch_reference``: run the PyTorch network (predict/) on the spikes of the input file.
* ``score``: TP / FP / FN, precision, recall, F1, latency against the annotated ripples, with the same rules as
  predict/ (``SNN_Ripples.evaluate_performance``).
* ``agreement``: SpiNNaker vs PyTorch detection by detection. SpiNNaker's output neuron has a refractory period
  (100 ms by default) that the PyTorch network does not have, so for this comparison only the same dead time is
  applied to the PyTorch detections; detections are then paired one-to-one within +-``tolerance_ms``. Each
  SpiNNaker projection has a 1 ms delay, so SpiNNaker is expected ~3 ms behind.
* ``plot_comparison`` / ``plot_offsets``: LFP + UP/DOWN spikes + annotations + detections of every source, and
  the histogram of the SpiNNaker - PyTorch time offsets.
"""

import contextlib
import io
import os
import sys
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from spinnaker.spinnaker_io import spike_times_to_binary
from spinnaker.pynn_conversion import NETS_DIR

# Scoring rules of predict/ (SNN_Ripples.run_prediction)
SCORE_KW = dict(start_counting=0, tolerance=20, max_detection_offset=100, fp_grouping_window=100, extra_tolerance=100)


def _stand_in(inp):
    """Minimal SNN_Ripples-like object built from an input file (annotations in samples at the spike rate)."""
    fs = inp["meta"]["fs_spikes"]
    recording = SimpleNamespace(name=inp["meta"]["session"], fs=fs, fs_spikes=fs,
                                ripples_GT=inp["ripples_GT_s"] * fs if len(inp["ripples_GT_s"]) else None)
    return SimpleNamespace(recording=recording, window=None, spk_out=None)


def score(spikes_ms, inp, label="", verbose=True):
    """
    Score detections (ms) against the annotated ripples of the input file, with predict/'s rules.

    Returns
    -------
    dict with TP, FP, FN, precision, recall, f1, mean / median latency (ms), number of detections
    """
    from predict.SNN_Runner import SNN_Ripples
    if verbose and label:
        print(f"--- {label}")
    with contextlib.redirect_stdout(sys.stdout if verbose else io.StringIO()):
        r = SNN_Ripples.evaluate_performance(_stand_in(inp), spikes_ms=np.asarray(spikes_ms, dtype=float), **SCORE_KW)
    tp, fp, fn = int(r["TP"]), int(r["FP"]), int(r["FN"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    lat = r["latencies"]
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "mean_latency_ms": float(np.mean(lat)) if len(lat) else np.nan,
            "median_latency_ms": float(np.median(lat)) if len(lat) else np.nan,
            "n_detections": int(len(spikes_ms))}


def pytorch_reference(inp, model, nets_dir=NETS_DIR, runner=None):
    """
    Run the PyTorch network ``model`` on the spikes of the input file (exactly the SpiNNaker input).

    Returns
    -------
    detection times (ms) of the PyTorch network (raw, without dead time)
    """
    from predict.SNN_Runner import SNN_Ripples
    if runner is None or runner.id != model:
        runner = SNN_Ripples(model_path=nets_dir, id=model)
    stand_in = _stand_in(inp)
    runner.recording = stand_in.recording
    runner.spikes = spike_times_to_binary(inp["spike_times"], inp["n_ms"])
    runner.run_prediction(verbose=False)
    return np.asarray(runner.spk_out, dtype=float)


def apply_dead_time(times_ms, dead_ms=100.0):
    """Keep a detection only if it comes more than ``dead_ms`` after the last kept one (output refractory period)."""
    kept, last = [], -np.inf
    for t in np.sort(np.asarray(times_ms, dtype=float)):
        if t - last > dead_ms:
            kept.append(t)
            last = t
    return np.asarray(kept)


def agreement(spinnaker_ms, pytorch_ms, tolerance_ms=10.0):
    """
    Pair SpiNNaker and PyTorch detections one-to-one (closest pairs first) within +-``tolerance_ms``.

    Returns
    -------
    dict: n_spinnaker, n_pytorch, matched, frac_spinnaker_matched, frac_pytorch_matched,
          offsets_ms (SpiNNaker - PyTorch, matched pairs), unmatched_spinnaker_ms, unmatched_pytorch_ms
    """
    a = np.sort(np.asarray(spinnaker_ms, dtype=float))
    b = np.sort(np.asarray(pytorch_ms, dtype=float))
    pairs = []
    for i, t in enumerate(a):
        lo, hi = np.searchsorted(b, t - tolerance_ms, "left"), np.searchsorted(b, t + tolerance_ms, "right")
        pairs += [(abs(t - b[j]), i, j) for j in range(lo, hi)]
    used_a, used_b, offsets = set(), set(), []
    for _, i, j in sorted(pairs):
        if i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j)
            offsets.append(a[i] - b[j])
    n = len(offsets)
    return {"n_spinnaker": len(a), "n_pytorch": len(b), "matched": n,
            "frac_spinnaker_matched": n / len(a) if len(a) else np.nan,
            "frac_pytorch_matched": n / len(b) if len(b) else np.nan,
            "offsets_ms": np.asarray(offsets),
            "unmatched_spinnaker_ms": np.delete(a, list(used_a)),
            "unmatched_pytorch_ms": np.delete(b, list(used_b))}


def print_agreement(ag, tolerance_ms=10.0, dead_ms=100.0):
    off = ag["offsets_ms"]
    print(f"SpiNNaker vs PyTorch (PyTorch with {dead_ms:g} ms dead time, match within +-{tolerance_ms:g} ms)")
    print(f"  SpiNNaker detections matched: {ag['matched']}/{ag['n_spinnaker']} ({100 * ag['frac_spinnaker_matched']:.1f} %)")
    print(f"  PyTorch detections matched:   {ag['matched']}/{ag['n_pytorch']} ({100 * ag['frac_pytorch_matched']:.1f} %)")
    if len(off):
        print(f"  offset SpiNNaker - PyTorch: median {np.median(off):+.1f} ms, mean {np.mean(off):+.2f} ms, "
              f"range [{off.min():+.0f}, {off.max():+.0f}] ms")


# --------------------------------------------------------------------- plotting
DETECTION_COLORS = {"SpiNNaker": "tab:purple", "PyTorch": "tab:green"}


def plot_comparison(inp, detections, window=None, ax=None, show_input=True):
    """
    Filtered LFP of the detection channel with UP/DOWN spikes, annotated ripples (gold), online closed-loop
    detections (red spans) and one row of ticks per entry of ``detections`` ({label: times in ms}).

    window : (start, end) in s (default: whole segment)
    """
    lfp, lfp_fs = inp["lfp"], inp["lfp_fs"]
    t = np.arange(len(lfp)) / lfp_fs
    w0, w1 = window if window is not None else (0.0, t[-1])
    m = (t >= w0) & (t <= w1)
    if ax is None:
        _, ax = plt.subplots(figsize=(15, 4.5))
    sig = lfp[m]
    ax.plot(t[m], sig, color="black", lw=0.6, alpha=0.85, label="LFP 100-250 Hz")
    ymin, ymax = float(sig.min()), float(sig.max())
    yr = ymax - ymin

    if show_input:
        up = np.asarray(inp["up_ms"]) / 1000
        dn = np.asarray(inp["down_ms"]) / 1000
        ax.vlines(up[(up >= w0) & (up <= w1)], ymax, ymax + 0.12 * yr, color="red", lw=0.5, alpha=0.5, label="UP")
        ax.vlines(dn[(dn >= w0) & (dn <= w1)], ymin - 0.12 * yr, ymin, color="blue", lw=0.5, alpha=0.5, label="DOWN")

    for k, (s, e) in enumerate(inp["ripples_GT_s"]):
        if e >= w0 and s <= w1:
            ax.axvspan(s, e, color="gold", alpha=0.3, label="annotated ripple" if k == 0 else None)
    first = True
    for s, e in inp["online_detections_s"]:
        if e >= w0 and s <= w1:
            ax.axvspan(s, max(e, s + 0.002), color="red", alpha=0.15, label="online SNN (closed loop)" if first else None)
            first = False

    for row, (label, times) in enumerate(detections.items()):
        ts = np.asarray(times, dtype=float) / 1000
        ts = ts[(ts >= w0) & (ts <= w1)]
        y = ymin - (0.3 + 0.2 * row) * yr
        ax.eventplot(ts, lineoffsets=y, linelengths=0.15 * yr, linewidths=1.5,
                     colors=DETECTION_COLORS.get(label, f"C{row}"), label=label)
    ax.set_xlim(w0, w1)
    ax.set_xlabel("time (s)")
    ax.set_yticks([])
    ax.set_title(f"{inp['meta']['session']}  (channel {inp['meta']['channel_1indexed']})")
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    return ax


def plot_offsets(ag, tolerance_ms=10.0, ax=None):
    """Histogram of SpiNNaker - PyTorch offsets of the matched detections (1 ms bins)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.5))
    bins = np.arange(-tolerance_ms - 0.5, tolerance_ms + 1.5, 1.0)
    ax.hist(ag["offsets_ms"], bins=bins, color="tab:purple", alpha=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SpiNNaker - PyTorch (ms)")
    ax.set_ylabel("matched detections")
    ax.set_title(f"{ag['matched']} matched detections")
    return ax
