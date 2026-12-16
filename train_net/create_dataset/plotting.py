import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
try:  # imported as train_net.create_dataset.plotting (notebooks)
    from . import utils
except ImportError:  # run from this folder
    import utils
from collections import defaultdict
import random

def plot_gt_distribution(windowed_gt_hfo):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(windowed_gt_hfo, bins=50, orientation='vertical', alpha=0.7, 
            color="#56B4E9", edgecolor='black', linewidth=0.6)

    # Labels and title
    ax.set_ylabel("Window Count", fontsize=14)
    ax.set_xlabel("Ground Truth Class", fontsize=14)
    ax.set_title("Distribution of Ripple GT Assignments", fontsize=16)

    # Style
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    ax.tick_params(axis='both', labelsize=14)

    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    return fig, ax

def window_plot(window_signal,window_spikes,gt,downsampled_fs=1000,factor=1,detection_window=(31,45,20,5)):
    print("Length of window signal:",len(window_signal))
    # Create a time vector for the x-axis
    time_signal = np.linspace(0,len(window_signal),len(window_signal))/(downsampled_fs*factor) # Assuming a sampling rate of 1000 Hz
    time_spikes=np.linspace(0,len(window_spikes),len(window_spikes))/(downsampled_fs) # Assuming a sampling rate of 1000 Hz
    # Create a figure and axis
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot the signal
    ax.plot(time_signal, window_signal, label='Signal', color='blue')

    # Plot the spikes
    peak=max(np.max(window_signal[:]),0.1)
    trough=min(np.min(window_signal[:]),-0.1)
    mean=np.mean(window_signal[:])
    ax.vlines(time_spikes[window_spikes[:,0] == 1],mean,peak, alpha=0.5,
            color='red', label='Positive Spikes' ,lw=0.5)
    ax.vlines(time_spikes[window_spikes[:,1] == 1], trough,mean, alpha=0.5,
            color='blue', label='Negative Spikes',lw=0.5)

    # Plot the ground truth (gt)
    if gt>=0:
        gt_time=np.array(gt)/downsampled_fs  # Convert to seconds
        ax.vlines(gt_time,trough*1.2,peak*1.2, color='green',linestyle="--", label='Ground Truth',alpha=0.5)
        ax.fill_between([gt_time-(detection_window[2]/downsampled_fs), gt_time+(detection_window[2]/downsampled_fs)],trough*1.2, peak*1.2, color='green', alpha=0.1)

    # Add labels and title
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(f"Signal with Spikes - {'Ripple' if gt >= 0 else 'No Ripple'}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')

    # Show the plot
    plt.show()

def plot_ripple_counts(total_counts_ripple, total_counts_nonripple):
    # Create figure and primary axis
    fig, ax1 = plt.subplots(figsize=(10, 6 ))

    # Plot first histogram (HFO)
    color1 = "#CC79A7"  # Orange
    counts1, bins1, patches1 = ax1.hist(total_counts_ripple, bins=50, alpha=0.6,
                                        label="Ripple Spike Count", color=color1, edgecolor='black')
    ax1.set_xlabel("Spike Count", fontsize=14)
    ax1.set_ylabel("Window Count (R)", fontsize=14, color=color1)
    ax1.tick_params(axis='y', labelcolor=color1,labelsize=14)

    # Create second y-axis
    ax2 = ax1.twinx()
    color2 = "#009E73"  # Blue
    counts2, bins2, patches2 = ax2.hist(total_counts_nonripple, bins=50, alpha=0.6,
                                        label="Non-Ripple Spike Count", color=color2, edgecolor='black')
    ax2.set_ylabel("Window Count (NR)", fontsize=14, color=color2)
    ax2.tick_params(axis='y', labelcolor=color2, labelsize=14)
    ax1.tick_params(axis='x', labelsize=14) 
    # Title and aesthetics
    plt.title("Spike Count Distribution", fontsize=16)
    fig.tight_layout()

    # Legends (merged manually since twin axes can't auto-combine legends)
    lines = [patches1[0], patches2[0]]
    labels = ["GT Ripple (R)", "Non-Ripple (NR)"]
    ax1.legend(lines, labels, loc="upper right", fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.5)
    plt.show()
    return fig, ax1


def run_full_eval(windowed_input,windowed_gt):
    """
    Perform an initial evaluation of the generated training dataset.

    This function summarizes the distribution of ripple and non-ripple windows,
    computes spike count statistics for each class, and visualizes the dataset
    characteristics. It is intended as a sanity check after window generation to
    verify class balance and input activity.

    The function performs the following analyses:
        - Counts ripple and non-ripple windows.
        - Computes the percentage of ripple windows.
        - Calculates the number of UP, DOWN, and total input spikes per window.
        - Reports the mean and median spike counts for both classes.
        - Plots the ground truth spike time distribution.
        - Plots the distribution of input spike counts.
        - Computes histogram separation metrics between ripple and non-ripple
          windows.

    Parameters
    ----------
    windowed_input : numpy.ndarray
        Windowed spikified input data of shape
        (n_windows, window_size, 2), where the last dimension contains
        UP and DOWN spike events.

    windowed_gt : numpy.ndarray
        Ground truth labels for each window.
        Values >= 0 correspond to ripple windows and indicate the target
        timestep at which the output neuron should spike.
        A value of -1 indicates a non-ripple window.

    Returns
    -------
    None
    """
    # Count the number of ripple and non-ripple windows
    GT_RIPPLE_MASK = windowed_gt >= 0

    num_ripple_windows = np.sum(GT_RIPPLE_MASK)
    print(f"Number of windows with an Ripple: {num_ripple_windows}")
    print(f"Percentage of windows with an Ripple: {num_ripple_windows / windowed_gt.shape[0] * 100:.2f}%")

    # Split the dataset according to the ground truth labels
    is_ripple = windowed_gt >= 0
    ripple_windows = windowed_input[is_ripple]       # shape: (N_Ripple, 180, 2)
    non_ripple_windows = windowed_input[~is_ripple]  # shape: (N_nonRipple, 180, 2)
    windowed_gt_ripple = windowed_gt[is_ripple]       # shape: (N_Ripple, 180, 2)
    windowed_gt_non_ripple = windowed_gt[~is_ripple]  # shape: (N_nonRipple, 180, 2)

    # Compute the number of UP, DOWN, and total spikes for each window
    ripple_up_counts = np.sum(ripple_windows[:, :, 0], axis=1)
    ripple_down_counts = np.sum(ripple_windows[:, :, 1], axis=1)
    og_total_ripple_counts= ripple_up_counts + ripple_down_counts
    non_ripple_up_counts = np.sum(non_ripple_windows[:, :, 0], axis=1)
    non_ripple_down_counts= np.sum(non_ripple_windows[:, :,1], axis=1)
    og_total_non_ripple_counts = non_ripple_up_counts + non_ripple_down_counts
    average_total_counts= (np.sum(og_total_ripple_counts)+np.sum(og_total_non_ripple_counts))/len(windowed_input)

    # Compute summary statistics of the input activity
    average_ripple_up_counts = np.mean(ripple_up_counts)
    average_ripple_down_counts = np.mean(ripple_down_counts)
    average_total_ripple_counts = np.mean(og_total_ripple_counts)
    average_non_ripple_up_counts = np.mean(non_ripple_up_counts)
    average_non_ripple_down_counts = np.mean(non_ripple_down_counts)
    average_total_non_ripple_counts = np.mean(og_total_non_ripple_counts)
    median_ripple_counts=np.median(og_total_ripple_counts)
    median_non_ripple_counts=np.median(og_total_non_ripple_counts)
    print(f"Average Ripple Up Counts: {average_ripple_up_counts}")
    print(f"Average Ripple Down Counts: {average_ripple_down_counts}")
    print(f"Average Total Ripple Counts: {average_total_ripple_counts}")
    print(f"Average Non-Ripple Up Counts: {average_non_ripple_up_counts}")
    print(f"Average Non-Ripple Down Counts: {average_non_ripple_down_counts}")
    print(f"Average Total Non-Ripple Counts: {average_total_non_ripple_counts}")
    print(f"Average Total Counts: {average_total_counts}")
    print(f"Median Ripple Counts: {median_ripple_counts}")
    print(f"Median Non-Ripple Counts: {median_non_ripple_counts}")
    # Visualize the distribution of target spike times and input activity
    fig,ax=plot_gt_distribution(windowed_gt_ripple)
    fig,ax=plot_ripple_counts(og_total_ripple_counts, og_total_non_ripple_counts)

    # Quantify the separability between ripple and non-ripple windows
    metrics_distance=utils.evaluate_histogram(og_total_ripple_counts, og_total_non_ripple_counts, bins=100)


