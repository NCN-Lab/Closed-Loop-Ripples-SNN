"""
This file contains functions for spikifying a continuous signal using an UP/DOWN encoding scheme.
The main function is spikify_signal, which takes a continuous signal and converts it into a binary spike train where each time step can have an UP spike, a DOWN spike, or no spike.
The spikification can be done using either an adaptive threshold that changes over time or a fixed threshold. The function also supports downsampling the signal and the resulting spike train.
The code includes helper functions for calculating thresholds, extracting spikes, and performing downsampling.




"""

import numpy as np

def average_downsampling(signal,factor):
    """
    Downsamples a signal from original_freq to target_freq using averaging.
    
    Parameters:
        signal (np.ndarray): Input signal to be downsampled
        factor (int): Downsampling factor (e.g., 30 to go from 30000 Hz to 1000 Hz)
    
    Returns:
        np.ndarray: Downsampled signal
    """
    
    n_samples = len(signal)
    n_bins = n_samples // factor
    
    # Trim excess samples if needed
    trimmed = signal[:n_bins * factor]
    
    # Reshape to (n_bins, factor)
    reshaped = trimmed.reshape(n_bins, factor)
    
    # Average within each bin
    downsampled_signal = reshaped.mean(axis=1)
    
    return downsampled_signal

def decimation_downsampling(signal,factor):
    """
    Downsamples a signal from original_freq to target_freq using decimation.
    
    Parameters:
        signal (np.ndarray): Input signal to be downsampled
        factor (int): Downsampling factor (e.g., 30 to go from 30000 Hz to 1000 Hz)
    
    Returns:
        np.ndarray: Downsampled signal
    """
    trim_len = len(signal) - (len(signal) % factor)
    signal = signal[:trim_len]
    downsampled_signal = signal[::factor]
    
    return downsampled_signal

def up_down_channel(signal,threshold,downsampled_fs,refractory=0,initial_value=None,return_value=False):
    """
    Converts a continuous signal into a binary spike train with UP and DOWN spikes based on a specified threshold using a Delta Modulation Encoding scheme
    Parameters:
    - signal (np.ndarray): The input continuous signal to be spikified.
    - threshold (float): The threshold for determining UP and DOWN spikes. An UP spike is generated when the signal increases by at least the threshold, and a DOWN spike is generated when the signal decreases by at least the threshold.
    - downsampled_fs (int): The sampling rate of the signal, used to calculate the refractory period in samples.
    - refractory (float, optional): The refractory period in seconds during which no new spikes can be generated after an UP or DOWN spike. Default is 0 (no refractory period).
    - initial_value (float, optional): The initial value of the signal for the first comparison. If None, the first value of the signal is used. Default is None.
    - return_value (bool, optional): Whether to return the final value of the signal after spikification. Default is False.
    """


    num_timesteps = len(signal)
    spikified = np.zeros((num_timesteps, 2 ))
    if initial_value is not None:	
        value = initial_value
    else:
        value=signal[0]
    

    refractory_samples = int(refractory*downsampled_fs)
    
    if refractory_samples == 0:
        refractory_samples = 1

    i = 0
    while i < num_timesteps:
        delta = signal[i] - value
        if delta >= threshold:
            spikified[i,0] = 1
            value = signal[i]
            i += refractory_samples  # skip refractory period

        elif delta <= -threshold:
            spikified[i,1] = 1
            value = signal[i]
            i += refractory_samples  # skip refractory period    

        else:
            i += 1  # no spike, move to next time step
    if return_value:

        return spikified, value
    else:
        return spikified
    
def extract_spikes_downsample(spike_train,factor,verbose=False):
    """
    Downsamples a binary (UP/DOWN) spike train from original_freq to target_freq
    keeping at most 1 spike per ms. Chooses the direction with more spikes in each window.
    
    Parameters:
        spike_train (np.ndarray): Shape (n_samples, 2), binary values for UP and DOWN
        factor (int): Downsampling factor (e.g., 30 to go from 30000 Hz to 1000 Hz)
    
    Returns:
        np.ndarray: Downsampled spike train (shape: n_bins, 2)
    """

    n_samples = spike_train.shape[0]
    n_bins = n_samples // factor
    
    # Trim excess samples if needed
    trimmed = spike_train[:n_bins * factor]
    # Total spikes before downsampling
    total_spikes_before = np.sum(trimmed)

    # Reshape to (n_bins, factor, 2)
    # Each row corresponds to 1 ms window with 30 time points of 2D spikes (UP/DOWN)
    reshaped = trimmed.reshape(n_bins, factor, 2)
    
    # Sum UP and DOWN spikes within each bin
    up_sum = reshaped[:, :, 0].sum(axis=1)
    down_sum = reshaped[:, :, 1].sum(axis=1)
    
    # Allocate result array
    result = np.zeros((n_bins, 2), dtype=int)
    
    # Assign dominant spike direction
    result[up_sum > down_sum, 0] = 1  # UP spike
    result[down_sum > up_sum, 1] = 1  # DOWN spike

    
    # If equal or both zero → remains [0, 0]
    # Total spikes after downsampling
    total_spikes_after = np.sum(result)
    # Print lost spike count
    spikes_lost = total_spikes_before - total_spikes_after
    if verbose:
        print(f"Total spikes before: {total_spikes_before}")
        print(f"Total spikes after: {total_spikes_after}")
        print(f"Spikes lost during downsampling: {spikes_lost}")

    return result,spikes_lost

def calculate_threshold(signal,downsampled_fs,window_size,sample_ratio,scaling_factor,verbose=False):
    """
    Calculates the baseline threshold for enconding a signal into spikes based on the absolute amplitude variation in non-overlapping windows.
    Inspired by the method described in " An electronic neuromorphic system for real-time detection of high frequency oscillations (HFO) in intracranial EEG" by Sharifshazileh et al. (2021).
    https://github.com/kburel/snn-hfo-detection/blob/main/snn_hfo_detection/functions/signal_to_spike/utility.py#L43
    Parameters:
    - signal (np.ndarray): The input continuous signal for which to calculate the threshold.
    - downsampled_fs (int): The sampling rate of the signal, used to calculate the duration and number of time steps.
    - window_size (float): The size of the sliding window in seconds for calculating the max-min amplitude variation.
    - sample_ratio (float): The ratio of the lowest variation samples to consider for calculating the mean variation. Should be between 0 and 1.
    - scaling_factor (float): A factor to scale the calculated mean variation to obtain the final threshold.
    - verbose (bool, optional): Whether to display verbose output during threshold calculation. Default is False.
    """

    times=np.arange(0, len(signal)) / downsampled_fs  # Time in seconds 
    min_time = np.min(times)
   
    if np.min(times) < 0:
        raise ValueError(
            f'Tried to find thresholds for a dataset with a negative time: {min_time}')
    
    duration = np.max(times) - min_time

    # Sanity Checks

    if verbose:
        print(f"Duration of the signal: {duration} seconds, between {np.min(times)} and {np.max(times)}")
        
    if duration <= 0:
        raise ValueError(
            f'Tried to find thresholds for a dataset with a duration that under or equal to zero. Got duration: {duration}')

    if len(signal) == 0:
        raise ValueError('signal is not allowed to be empty, but was'
                         )
    if len(times) == 0:
        raise ValueError('times is not allowed to be empty, but was')

    if len(signal) != len(times):
        raise ValueError(
            f'signals and times need to have corresponding indices, but signals has length {len(signal)} while times has length {len(times)}')

    if not 0 < sample_ratio < 1:
        raise ValueError(
            f'sample_ratio must be a value between 0 and 1, but was {sample_ratio}'
        )

    # Calculate number of time steps based on duration and window size
    num_timesteps = int(np.ceil(duration / window_size))

    if verbose:
        print(f"Number of time steps: {num_timesteps} for window size {window_size} seconds")

    
    max_min_amplitude = np.zeros((num_timesteps, 2))

    for interval_nr, interval_start in enumerate(np.arange(start=0, stop=duration, step=window_size)):
        interval_end = interval_start + window_size
        index = np.where((times >= interval_start) & (times <= interval_end))
        max_amplitude = np.max(signal[index])
        min_amplitude = np.min(signal[index])
        max_min_amplitude[interval_nr, 0] = max_amplitude
        max_min_amplitude[interval_nr, 1] = min_amplitude
   
    variation=np.abs(max_min_amplitude[:,0]-max_min_amplitude[:,1]) # Calculate the amplitude variation (max - min) for each window
    sorted_variation = np.sort(variation) # Sort the variations in ascending order
    chosen = max(1, int(len(sorted_variation) * sample_ratio)) # Calculate the number of samples to consider based on the sample_ratio, ensuring at least 1 sample is chosen
    threshold=scaling_factor*np.mean(sorted_variation[:chosen]) # Calculate the mean of the lowest variation samples and scale it by the scaling_factor to get the final threshold
        
    return threshold




def spikify_signal(
    signal,
    fs,
    time_max=20.0,
    overlap=0.5,
    adapt_threshold=True,
    window_size=0.10,
    sample_ratio=0.25,
    scaling_factor=1.0,
    refractory=0,
    factor=30,
    initial_value=None,
    verbose=False,
):
    """
    Function to convert a continuous signal into a binary spike train using an UP/DOWN encoding scheme based on a specified threshold. 
    The function supports both adaptive and fixed threshold modes, as well as downsampling the signal and the resulting spike train.
    
    Parameters:
    - signal (np.ndarray): The input continuous signal to be spikified.
    - fs (int): The sampling rate of the input signal in Hz.
    - time_max (float, optional): The time duration for the baseline calculation. Default is 20.0 seconds.
    - overlap (float, optional): The overlap ratio between consecutive windows for adaptive threshold calculation. Should be between 0 and 1. Default is 0.5 (50% overlap).
    - adapt_threshold (bool, optional): Whether to use an adaptive threshold that changes over time. Default is True.
    - window_size (float, optional): The size of the sliding window in seconds for calculating the max-min amplitude variation when using adaptive threshold. Default is 0.10 seconds.
    - sample_ratio (float, optional): The ratio of the lowest variation samples to consider for calculating the mean variation when using adaptive threshold. Should be between 0 and 1. Default is 0.25 (25%).
    - scaling_factor (float, optional): A factor to scale the calculated mean variation to obtain the final threshold when using adaptive threshold. Default is 1.0 (no scaling).
    - refractory (float, optional): The refractory period in seconds during which no new spikes can be generated after an UP or DOWN spike. Default is 0 (no refractory period).
    - factor (int, optional): The downsampling factor for the resulting spike train. For example, a factor of 30 would downsample from 30000 Hz to 1000 Hz. Default is 30.
    - initial_value (float, optional): The initial value of the signal for the first comparison when using adaptive threshold. If None, the first value of the signal is used. Default is None.
    - verbose (bool, optional): Whether to display verbose output during spikification. Default is False.
    
    Returns:
     - spikified (np.ndarray): A binary spike train of shape (n_samples, 2), where the first column represents UP spikes and the second column represents DOWN spikes.
     - thresholds (list, optional): A list of thresholds used for each window when using adaptive threshold mode. Only returned if adapt_threshold is True.
    
    """

    N = len(signal)
    out_len = N // factor if factor > 1 else N
    spikified = np.zeros((out_len, 2))

    win = int(fs * time_max)
    step = int(fs * overlap * time_max)

    # -------- THRESHOLD HELPERS --------
    def compute_threshold(x):
        return calculate_threshold(x, fs, window_size, sample_ratio, scaling_factor)

    def get_threshold_window(signal, t):
        """Sliding window for adaptive threshold."""
        if t < win:
            return signal[:win]
        else:
            return signal[t - win:t]

    if verbose:
        print(f"[spikify] N={N}, out_len={out_len}, win={win}, step={step}, factor={factor}")

    # =============================
    # ADAPTIVE THRESHOLD MODE
    # =============================
    if adapt_threshold:

        thresholds = []

        for t in range(0, N, step):

            # --- sliding threshold window ---
            tw = get_threshold_window(signal, t)

            thr = compute_threshold(tw)
            thresholds.append(thr)

            # --- extract chunk ---
            r_edge = min(t + step, N)
            chunk = signal[t:r_edge]

            # --- spiking ---
            spk, initial_value = up_down_channel(
                chunk, thr, fs, refractory,
                initial_value=initial_value, return_value=True
            )

            # Downsample spikes if using factor
            if factor > 1:
                spk, _ = extract_spikes_downsample(spk, factor)

            L = t // factor
            R = r_edge // factor
            spikified[L:R] = spk

        if verbose:
            print("Spikification complete.")
            print(f"UP spikes:   {np.sum(spikified[:,0])}")
            print(f"DOWN spikes: {np.sum(spikified[:,1])}")

        return spikified, thresholds

    # =============================
    # FIXED THRESHOLD MODE
    # =============================
    else:
        thr = compute_threshold(signal[:win])

        spk = up_down_channel(signal, thr, fs, refractory,
                              initial_value=None, return_value=False)

        if factor > 1:
            spk, _ = extract_spikes_downsample(spk, factor)

        return spk, thr
