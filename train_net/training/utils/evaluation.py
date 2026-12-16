"""
Windowed evaluation of the SNN: each window is classified from the time of the first output spike.

  - GT window (label = spike time t_gt): TP if the first spike falls in [t_gt - w0, t_gt + w1], else FN;
  - non-ripple window (label = -1): FP if the network spikes at all, else TN.

The default detection window (31, 45) ms matches the one used in the paper.
"""

import numpy as np
import torch

EXTRA_STEPS = 5  # zero-input steps appended to every window (same as during training)


def first_spike_times(out_spikes):
    """(batch, time, 1) output spikes -> (batch,) index of the first spike, -1 when the neuron never spikes."""
    spikes = out_spikes[..., 0] > 0
    first = torch.argmax(spikes.int(), dim=1)
    first[~spikes.any(dim=1)] = -1
    return first


def windowed_metrics(first_spikes, gt, detection_window=(31, 45)):
    """Confusion matrix and summary metrics from first-spike times and window labels (numpy or tensors)."""
    first_spikes = np.asarray(first_spikes)
    gt = np.asarray(gt)
    ripple = gt >= 0
    detected = (first_spikes >= 0) & (first_spikes >= gt - detection_window[0]) & (first_spikes <= gt + detection_window[1])
    TP = int(np.sum(ripple & detected))
    FN = int(np.sum(ripple & ~detected))
    FP = int(np.sum(~ripple & (first_spikes >= 0)))
    TN = int(np.sum(~ripple & (first_spikes < 0)))
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    return {
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "Precision": precision, "Recall": recall,
        "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "FPR": FP / (FP + TN) if FP + TN else 0.0,
        "Accuracy": (TP + TN) / max(len(gt), 1),
    }


@torch.no_grad()
def evaluate_model(net, loader, device="cpu", detection_window=(31, 45)):
    """
    Run ``net`` on every window of ``loader`` (each window from a clean state, plus EXTRA_STEPS) and score it.

    Returns
    -------
    metrics : dict (see ``windowed_metrics``) plus "first_spikes" and "gt" arrays.
    """
    net.eval()
    firsts, labels = [], []
    for data, targets in loader:
        out = net(data.to(device), reset=True, extra_steps=EXTRA_STEPS)
        firsts.append(first_spike_times(out).cpu())
        labels.append(targets.cpu())
    firsts, labels = torch.cat(firsts).numpy(), torch.cat(labels).numpy()
    metrics = windowed_metrics(firsts, labels, detection_window)
    metrics.update(first_spikes=firsts, gt=labels)
    return metrics
