import numpy as np
from scipy.spatial import distance
from scipy.stats import entropy, chisquare
from pyemd import emd
from enum import Enum
from typing import Callable
import random
import torch
from collections import defaultdict
import random

def undersample_majority(input_data, gt, c1_mask = None,multiplier=1) -> tuple[np.ndarray, np.ndarray]:
    '''
    Class Balancing Technique: Under-sample the majority class
    Only implemented for binary classification (2-classes: 0 and 1)

    Parameters:
    - input_data: Input Data.
        Shape: (num_samples, input_shape)
    - gt: Ground Truth.
        Shape: (num_samples, gt_shape).
    - c1_mask: Mask for the C1 class. If None, it will be calculated.
        Shape: (num_samples,).

    Returns:
    - balanced_input_data: Balanced Input Data
    - balanced_gt: Balanced Ground Truth
    '''

    if c1_mask is None:
        # Ripples: gt != -1, Non-ripples: gt == -1
        non_ripple_indices = np.where(gt == -1)[0]
        ripple_indices = np.where(gt != -1)[0]
    else:
        non_ripple_indices = np.where(c1_mask == 0)[0]
        ripple_indices = np.where(c1_mask == 1)[0]

    # Identify majority/minority classes
    if len(non_ripple_indices) > len(ripple_indices):
        majority_indices, minority_indices = non_ripple_indices, ripple_indices
    else:
        majority_indices, minority_indices = ripple_indices, non_ripple_indices

    # Calculate number of samples to keep
    num_minority = len(minority_indices)
    num_majority_to_keep = int(min(len(majority_indices), multiplier * num_minority))

    # Shuffle and slice
    np.random.shuffle(majority_indices)
    np.random.shuffle(minority_indices)

    selected_majority = majority_indices[:num_majority_to_keep]
    selected_minority = minority_indices[:num_minority]

    # Combine and sort
    balanced_indices = np.sort(np.concatenate((selected_majority, selected_minority)))

    # Retrieve data
    balanced_input_data = input_data[balanced_indices]
    balanced_gt = gt[balanced_indices]


    # Return the balanced data
    return balanced_input_data, balanced_gt


def evaluate_histogram(data1, data2, bins=50):

    hist1=np.histogram(data1, bins=bins)
    hist2=np.histogram(data2, bins=bins)
    
    dict_metrics = {}
    h1 = hist1[0].astype(np.float64)
    h2 = hist2[0].astype(np.float64)

    epsilon = 1e-8
    h1 += epsilon
    h2 += epsilon
    h1 /= np.sum(h1)
    h2 /= np.sum(h2)

    ### 1. Bhattacharyya Distance
    bc = np.sum(np.sqrt(h1 * h2))  # Bhattacharyya coefficient
    bhatta_dist = -np.log(bc + 1e-10)  # Avoid log(0)
    print(f"Bhattacharyya Distance: {bhatta_dist:.4f}")
    dict_metrics["Bhattacharyya Distance"] = bhatta_dist

    ### 2. KL Divergence
    kl_div = entropy(h1, h2)
    print(f"KL Divergence: {kl_div:.4f}")
    dict_metrics["KL Divergence"] = kl_div

    ### 3. Earth Mover’s Distance (EMD)
    # Distance matrix: 1D histogram → distances between bin positions
    bin_ids = np.arange(len(h1)).astype(np.float64)
    distance_matrix = np.abs(np.subtract.outer(bin_ids, bin_ids))
    emd_value = emd(h1, h2, distance_matrix)
    print(f"Earth Mover’s Distance: {emd_value:.4f}")
    dict_metrics["Earth Mover’s Distance"] = emd_value

    ### 4. Chi-Square Test
    # Assumes hist1 is observed, hist2 is expected
    chi_stat, chi_p = chisquare(h1* np.sum(h1), h2* np.sum(h2))
    print(f"Chi-Square Statistic: {chi_stat:.4f}, p-value: {chi_p:.4f}")
    dict_metrics["Chi-Square Statistic"] = chi_stat
    dict_metrics["Chi-Square p-value"] = chi_p
    



    return dict_metrics

def only_some_channels_per_ripple(windows, gt, ripple_ids, top_channels):
    """
    Retains the top N most active windows (based on spike count) per ripple event,
    while keeping all non-HFO windows.

    Args:
        windows (np.ndarray): shape (N, T, 2)
        gt (np.ndarray): shape (N,)
        ripple_ids (np.ndarray): shape (N,)
        top_channels (int): number of most spiking channels to keep per ripple

    Returns:
        filtered_windows, filtered_gt, filtered_ripple_ids
    """
    ripple_groups = defaultdict(list)
    filtered_windows = []
    filtered_gt = []
    filtered_ripple_ids = []

    for idx, (window, label, ripple_id) in enumerate(zip(windows, gt, ripple_ids)):
        if label == -1:
            # Keep non-HFO windows
            filtered_windows.append(window)
            filtered_gt.append(label)
            filtered_ripple_ids.append(ripple_id)
        else:
            # Group HFO windows by ripple ID
            ripple_groups[ripple_id].append((idx, window, label))

    for group in ripple_groups.values():
        # Rank by total spike count
        group_sorted = sorted(group, key=lambda x: np.sum(x[1]), reverse=True)
        top = group_sorted[:top_channels]
        for idx, window, label in top:
            filtered_windows.append(window)
            filtered_gt.append(label)
            filtered_ripple_ids.append(ripple_ids[idx])

    return (
        np.array(filtered_windows),
        np.array(filtered_gt, dtype=np.float32),
        np.array(filtered_ripple_ids)
    )


def drop_linear(score, threshold, inverse=False, max_prob=1.0, multiplier=1.0,decay=3.0):
    # Compute directional difference
    diff = (threshold - score) if inverse else (score - threshold)
    if diff <= 0:
        return 0.0
    prob = min((diff * multiplier) / threshold, 1.0) * max_prob
    return prob

def drop_quadratic(score, threshold, inverse=False, max_prob=1.0,decay=3.0,multiplier=1.0):
    diff = (threshold - score) if inverse else (score - threshold)
    if diff <= 0:
        return 0.0
    x = diff / threshold
    prob = min(x**2, 1.0) * max_prob
    return prob

def drop_exponential(score, threshold, inverse=False, max_prob=1.0, multiplier=1, decay=3.0):
    diff = (threshold - score) if inverse else (score - threshold)
    if diff <= 0:
        return 0.0
    x = diff / threshold
    prob = (1 - np.exp(-decay * x))
    return min(prob, 1.0) * max_prob

def drop_logistic(score, threshold, inverse=False, max_prob=1.0, multiplier=1,decay=10.0):
    diff = (threshold - score) if inverse else (score - threshold)
    # Normalize to [−∞, +∞]
    rel = diff / threshold
    # Apply logistic growth
    prob = max_prob / (1 + np.exp(-decay * rel))
    # Ensure zero when diff ≤ 0
    return prob if diff > 0 else 0.0

def drop_all(score, threshold, inverse=False, max_prob=1.0, multiplier=1,decay=10.0):
    return max_prob


def min_max_spike_threshold_prob(windows, gt, ripple_ids, thresholds, max_prob=1.0,multiplier=1,decay=3.0,drop_fn=drop_linear):
    """
    Filters spike windows based on spike activity thresholds with a probability-based approach.

    Args:
        windows (np.ndarray): shape (N, T, 2)
        gt (np.ndarray): shape (N,)
        ripple_ids (list or np.ndarray): IDs for ripple tracking
        thresholds (tuple): (non_hfo_threshold, hfo_activity_threshold)
        max_prob (float): maximum probability of dropping a window (0.0 to 1.0)

    Returns:
        filtered_windows, filtered_gt, filtered_ripple_ids
    """
    cleaned_windows = []
    cleaned_gt = []
    cleaned_ripple_ids = []
    false_pos = 0
    false_neg = 0
    def drop_prob(score, threshold, inverse=False):
        """Probability increases the more 'wrong' the value is."""
        diff = abs(score - threshold)*multiplier
        ratio = diff / threshold if threshold != 0 else 1
        prob = min(ratio, 1.0) * max_prob
        return 1.0 - prob if inverse else prob
    
    def exp_drop_prob(score,threshold,inverse=False,steepness=5.0):
        if threshold == 0:
            return max_prob  # Avoid division by zero

        # Compute relative difference from threshold
        rel_diff = (score - threshold) / threshold

        # Invert direction if needed (e.g., for HFOs with too few spikes)
        if inverse:
            rel_diff *= -1

        # Compute logistic drop probability
        prob = max_prob / (1 + np.exp(-steepness * rel_diff))
        return prob

    for window, label, id in zip(windows, gt, ripple_ids):
        total_spikes = np.sum(window)

        if label == -1:  # Non-HFO (False Negatives)
            if total_spikes>thresholds[0]:
                prob = drop_fn(total_spikes,thresholds[0],inverse=False,max_prob=max_prob,multiplier=multiplier,decay=decay)
                if random.random() < prob:
                    print(f"False Negative Removed (Prob {prob:.2f}) - Spikes: {total_spikes}")
                    false_neg+=1
                    continue

        else:  # True or False Positive
            spike_time = int(label)
            # pre_spikes = np.sum(window[spike_time - MEAN_DETECTION_OFFSET:])
            if total_spikes  < thresholds[1]:
                prob = drop_fn(total_spikes,thresholds[1],inverse=True,max_prob=max_prob,multiplier=multiplier,decay=decay)
                if random.random() < prob:
                    print(f"False Positive Removed (Prob {prob:.2f}) - Spikes: {total_spikes}")
                    false_pos+=1
                    continue

        cleaned_windows.append(window)
        cleaned_gt.append(label)
        cleaned_ripple_ids.append(id)

    removed = len(windows) - len(cleaned_windows)
    print(f"Removed {removed} windows probabilistically!")
    print("False Positives Removed: ", false_pos)
    print("False Negatives Removed: ", false_neg)
    return np.array(cleaned_windows), np.array(cleaned_gt), np.array(cleaned_ripple_ids)
