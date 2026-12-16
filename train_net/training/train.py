"""
Generic training machinery for the ripple SNN (used by 03_train_snn.ipynb).

What you usually iterate on — the alpha/beta initialisation, ``weight_init``, the optimizer / scheduler
and the loss — is defined in the notebook and passed in here as objects, so changing them only requires
re-running a notebook cell.

    out_spikes = net(x, reset=True, extra_steps=5)      # every window starts from a clean state
    loss = loss_fn(out_spikes (time, batch, 1), gt (batch, 1))
"""

import copy
import json
import os

import numpy as np
import pandas as pd
import torch

try:  # imported as train_net.training.train (notebooks)
    from .utils.evaluation import EXTRA_STEPS, first_spike_times, windowed_metrics
except ImportError:  # run from this folder
    from utils.evaluation import EXTRA_STEPS, first_spike_times, windowed_metrics

DECAYS = ("lif1.alpha", "lif1.beta", "lif2.alpha", "lif2.beta", "lif_out.alpha", "lif_out.beta")


def clamp_decays(net, low=0.01, high=0.99):
    """Keep every learnable alpha / beta inside [low, high] (applied after each optimizer step)."""
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name in DECAYS:
                param.clamp_(min=low, max=high)


def forward_step(net, data, gt, loss_fn, acc_fn, optimizer=None, clamp=(0.01, 0.99), detection_window=(31, 45)):
    """
    One batch: forward pass, loss and accuracy; with an ``optimizer`` also backward pass, update and clamp.

    Parameters
    ----------
    data : (batch, time, 2) spike windows. gt : (batch,) label per window (spike time or -1).
    loss_fn, acc_fn : called as ``fn(out_spikes, gt)`` with out_spikes (time, batch, 1) and gt (batch, 1).
    optimizer : None for evaluation (no gradients).
    detection_window : (before, after) steps around the label for the raw accuracy, as in ``evaluate_model``.

    Returns
    -------
    (loss, accuracy, raw_correct): loss and accuracy as floats; raw_correct is the number of windows of the
    batch classified correctly by ``windowed_metrics`` (TP + TN: first spike inside the detection window of a
    ripple window, no spike in a non-ripple window).
    """
    training = optimizer is not None
    net.train(training)
    gt = gt.unsqueeze(1)
    with torch.set_grad_enabled(training):
        out_spikes = net(data, reset=True, extra_steps=EXTRA_STEPS).transpose(0, 1)  # (time, batch, 1)
        loss = loss_fn(out_spikes, gt.clone())
    acc = acc_fn(out_spikes.detach(), gt)
    counts = windowed_metrics(first_spike_times(out_spikes.detach().transpose(0, 1)).cpu().numpy(),
                              gt[:, 0].cpu().numpy(), detection_window)
    raw_correct = counts["TP"] + counts["TN"]

    if training:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if clamp is not None:
            clamp_decays(net, *clamp)
    return loss.item(), float(acc), raw_correct


def _run_epoch(net, loader, loss_fn, acc_fn, device, optimizer=None, clamp=None, detection_window=(31, 45)):
    """Per-batch losses, accuracies and raw accuracies, plus the raw accuracy over all windows of the epoch."""
    losses, accs, raw_accs = [], [], []
    correct = total = 0
    for data, targets in loader:
        loss, acc, raw_correct = forward_step(net, data.to(device), targets.to(device), loss_fn, acc_fn,
                                              optimizer, clamp, detection_window)
        losses.append(loss)
        accs.append(acc)
        raw_accs.append(raw_correct / len(targets))
        correct += raw_correct
        total += len(targets)
    return losses, accs, raw_accs, correct / max(total, 1)


def train(net, train_loader, test_loader, optimizer, loss_fn, acc_fn, scheduler=None, epochs=400,
          device="cpu", min_epochs=50, patience=15, min_loss_delta=0.001, min_acc_delta=0.0001,
          clamp=(0.01, 0.99), detection_window=(31, 45), verbose=True):
    """
    Train with early stopping on the test set.

    An epoch "improves" when the test loss drops by more than ``min_loss_delta`` (relative) or the test
    accuracy rises by more than ``min_acc_delta`` (relative); the best model is the one with the best test
    accuracy. After ``min_epochs`` epochs, training stops when nothing improved for ``patience`` epochs.

    Besides ``acc`` (from ``acc_fn``), every epoch also records ``raw_acc``: the fraction of windows the network
    classifies correctly with the windowed rule of ``evaluate_model`` (first spike within ``detection_window``
    of a ripple label, no spike in a non-ripple window), i.e. its "Accuracy". It is only monitored, not used
    for early stopping or model selection. The train raw accuracy is measured during the epoch, while the
    weights are still being updated.

    Returns
    -------
    dict with: initial_state, best_state, final_state, best_epoch, epochs (DataFrame with the mean
    train / test loss, accuracy and raw accuracy per epoch; row 0 is before training) and iterations
    (per-batch histories).
    """
    initial_state = copy.deepcopy(net.state_dict())
    hist = {"loss": [], "acc": [], "raw_acc": [], "test_loss": [], "test_acc": [], "test_raw_acc": []}
    rows = []

    # Test pass before training
    test_loss, test_acc, test_raw, test_raw_acc = _run_epoch(net, test_loader, loss_fn, acc_fn, device,
                                                             detection_window=detection_window)
    hist["test_loss"] += test_loss
    hist["test_acc"] += test_acc
    hist["test_raw_acc"] += test_raw
    best_loss, best_acc = np.mean(test_loss), np.nanmean(test_acc)
    rows.append({"train_loss": np.nan, "train_acc": np.nan, "train_raw_acc": np.nan,
                 "test_loss": best_loss, "test_acc": best_acc, "test_raw_acc": test_raw_acc})
    if verbose:
        print(f"Before training | test loss {best_loss:.4f} | test acc {best_acc:.4f} | test raw acc {test_raw_acc:.4f}")

    best_state, best_epoch, epochs_no_improve = copy.deepcopy(net.state_dict()), -1, 0
    for epoch in range(epochs):
        loss, acc, raw, raw_acc = _run_epoch(net, train_loader, loss_fn, acc_fn, device, optimizer, clamp,
                                             detection_window)
        test_loss, test_acc, test_raw, test_raw_acc = _run_epoch(net, test_loader, loss_fn, acc_fn, device,
                                                                 detection_window=detection_window)
        for key, values in zip(hist, (loss, acc, raw, test_loss, test_acc, test_raw)):
            hist[key] += values
        row = {"train_loss": np.mean(loss), "train_acc": np.nanmean(acc), "train_raw_acc": raw_acc,
               "test_loss": np.mean(test_loss), "test_acc": np.nanmean(test_acc), "test_raw_acc": test_raw_acc}
        rows.append(row)

        loss_improved = row["test_loss"] < best_loss * (1 - min_loss_delta)
        acc_improved = row["test_acc"] > best_acc * (1 + min_acc_delta)
        if loss_improved or acc_improved:
            best_loss, best_acc, epochs_no_improve = row["test_loss"], row["test_acc"], 0
            if acc_improved:
                best_state, best_epoch = copy.deepcopy(net.state_dict()), epoch
        elif epoch > min_epochs:
            epochs_no_improve += 1

        if verbose:
            mark = "*" if best_epoch == epoch else " "
            print(f"Epoch {epoch:3d}{mark}| train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} "
                  f"raw {row['train_raw_acc']:.4f} | test loss {row['test_loss']:.4f} acc {row['test_acc']:.4f} "
                  f"raw {row['test_raw_acc']:.4f}")
        if epochs_no_improve >= patience and epoch > min_epochs:
            if verbose:
                print(f"Early stopping at epoch {epoch} ({patience} epochs without improvement).")
            break
        if scheduler is not None:
            scheduler.step()

    return {
        "initial_state": initial_state,
        "best_state": best_state,
        "final_state": copy.deepcopy(net.state_dict()),
        "best_epoch": best_epoch,
        "epochs": pd.DataFrame(rows).rename_axis("epoch"),
        "iterations": {k: np.asarray(v) for k, v in hist.items()},
    }


def save_run(run_dir, run_id, seed, result, report=None):
    """
    Save a training run. The best checkpoint is ``best_net_<run_id>_SEED<seed>.pth`` (the naming of
    ``nets/``), so it can be used directly by predict/ and the validation notebook.

    Files: initial_/final_/best_net_<run_id>_SEED<seed>.pth, epoch_history_*.csv, iteration_history_*.npz
    and, if given, validation_report_*.json. Returns the path of the best checkpoint.
    """
    os.makedirs(run_dir, exist_ok=True)
    tag = f"{run_id}_SEED{seed}"
    torch.save(result["initial_state"], os.path.join(run_dir, f"initial_net_{tag}.pth"))
    torch.save(result["final_state"], os.path.join(run_dir, f"final_net_{tag}.pth"))
    best_path = os.path.join(run_dir, f"best_net_{tag}.pth")
    torch.save(result["best_state"], best_path)
    result["epochs"].to_csv(os.path.join(run_dir, f"epoch_history_{tag}.csv"))
    np.savez(os.path.join(run_dir, f"iteration_history_{tag}.npz"), **result["iterations"])
    if report is not None:
        with open(os.path.join(run_dir, f"validation_report_{tag}.json"), "w") as f:
            json.dump(report, f, indent=4, default=float)
    return best_path
