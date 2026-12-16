"""
Step 4 of the dataset pipeline: balance the windows and split them into the train / test sets used by
train_net/training.

    windows (make_windows.py) -> balance_and_split -> train_net/datasets/dataset_<id>.npz
                                                      (train_data, train_gt, test_data, test_gt)
"""

import os

import numpy as np
from sklearn.model_selection import train_test_split

DATASETS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")


def undersample(windows, gt, multiplier=0.5, rng=None):
    """
    Keep every ripple window (gt >= 0) and a random subset of ``multiplier`` x as many non-ripple
    windows (gt == -1). The class mask is computed from ``gt`` itself, so it always matches ``windows``.

    Returns the selected windows and labels, in their original order.
    """
    rng = np.random.default_rng(rng)
    gt = np.asarray(gt)
    ripple_idx = np.flatnonzero(gt >= 0)
    non_ripple_idx = np.flatnonzero(gt < 0)
    n_keep = int(min(len(non_ripple_idx), multiplier * len(ripple_idx)))
    keep = np.sort(np.concatenate([ripple_idx, rng.choice(non_ripple_idx, size=n_keep, replace=False)]))
    return windows[keep], gt[keep]


def balance_and_split(windows, gt, multiplier=0.5, test_size=0.15, seed=0):
    """
    Undersample the non-ripple windows and make a stratified train / test split.

    Parameters
    ----------
    windows : (N, window_size, 2) spike windows.
    gt : (N,) label per window: spike time step (ms) or -1 for no ripple.
    multiplier : non-ripple windows kept per ripple window.
    test_size : fraction of windows in the test set.
    seed : seed of the undersampling and of the split (reproducible datasets).

    Returns
    -------
    dict with train_data, train_gt, test_data, test_gt.
    """
    balanced, balanced_gt = undersample(windows, gt, multiplier=multiplier, rng=seed)
    train_data, test_data, train_gt, test_gt = train_test_split(
        balanced, balanced_gt, test_size=test_size, stratify=balanced_gt >= 0, random_state=seed)
    return {"train_data": train_data, "train_gt": train_gt, "test_data": test_data, "test_gt": test_gt}


def save_dataset(dataset, identifier, path=DATASETS_PATH):
    """Save the output of balance_and_split as ``<path>/dataset_<identifier>.npz``. Returns the file path."""
    os.makedirs(path, exist_ok=True)
    file = os.path.join(path, f"dataset_{identifier}.npz")
    np.savez(file, **dataset)
    return file


def load_dataset(identifier, path=DATASETS_PATH):
    """Load ``dataset_<identifier>.npz`` as a dict of arrays."""
    with np.load(os.path.join(path, f"dataset_{identifier}.npz")) as f:
        return {k: f[k] for k in f.files}
