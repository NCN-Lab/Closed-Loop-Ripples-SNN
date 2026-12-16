"""
Step 3 of the dataset pipeline: cut the spikified sessions into fixed-size windows with one label each.

For every session the ``top_channels`` channels with the highest ripple-band power are kept, and each
channel is cut into WINDOW_SIZE-ms windows every WINDOW_SHIFT ms. Windows with fewer than ``min_spikes``
input spikes are dropped. The label of a window is the time step (ms, within the window) at which the
network should spike, or -1 when there is no ripple:
  - ``peak_power=True`` (used for the paper): the time of the ripple-power peak, if it falls in
    [min_detection_offset, WINDOW_SIZE - max_detection_offset];
  - ``peak_power=False``: ripple start + mean_detection_offset, if the ripple starts inside the window
    early enough for a detection.
Windows that contain only part of a ripple are skipped, so the network is never trained to stay silent
on a ripple.

Inputs: the outputs of make_spikified_data.py and calc_ripple_power_top.py (``spikified_path``).
Output (``save_path/filename``): windowed (N, WINDOW_SIZE, 2), windowed_gt (N,), filtered_windows,
ripple_ids (N,) and, with peak_power, power_windows.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import numpy as np
from collections import defaultdict
import read_data.spikify_signal as spikify
import pandas as pd
try:  # imported as train_net.create_dataset.make_windows (notebooks)
    from .calc_ripple_power_top import calculate_ripple_power
except ImportError:  # run as a script from this folder
    from calc_ripple_power_top import calculate_ripple_power
from read_data.liset_lab_reader import Liset_Lab_Reader
from read_data.read_aux import list_session_folders

DEFAULT_CONFIG_WINDOWING = {
    "window_shift": 120,          # ms between window starts
    "window_size": 180,           # ms per window
    "min_spikes": 3,              # windows with fewer input spikes are dropped
    "min_detection_offset": 18,   # ms: earliest label position in the window
    "mean_detection_offset": 31,  # ms after ripple start (peak_power=False labels)
    "max_detection_offset": 45,   # ms: latest label position before the window end
    "top_channels": 3,            # channels kept per session (highest ripple power)
    "fraction": (0, 1),           # fraction of each session to use
    "recalculate_ripple_power": False,
}


def make_windows_training(DATA_PATH, spikified_path, CONFIG_WINDOWING=None, save_path=None, filename="windowed.npz",
                          peak_power=True, sessions=None, reader=Liset_Lab_Reader, reader_kwargs=None, verbose=False):
    """
    Cut the spikified sessions into labelled windows (see the module docstring).

    Parameters
    ----------
    DATA_PATH : folder with the sessions (only used to compute the ripple power if it is not cached).
    spikified_path : folder with the make_spikified_data.py / calc_ripple_power_top.py outputs.
    CONFIG_WINDOWING : options (see DEFAULT_CONFIG_WINDOWING).
    save_path, filename : where to save the windows (nothing is saved when save_path is None).
    peak_power : label at the ripple-power peak (True, paper) or at ripple start + mean_detection_offset.
    sessions : session names (default: every subfolder of DATA_PATH).
    reader, reader_kwargs : passed to calculate_ripple_power when the power is not cached yet.
    verbose : print a line for every skipped / labelled window.
    """
    CONFIG_WINDOWING = {**DEFAULT_CONFIG_WINDOWING, **(CONFIG_WINDOWING or {})}
    log = print if verbose else (lambda *args, **kwargs: None)  # per-window messages
    if sessions is None:
        sessions = list_session_folders(DATA_PATH)
    WINDOW_SHIFT=CONFIG_WINDOWING.get("window_shift", 120) # Shift of the sliding window in ms
    WINDOW_SIZE=CONFIG_WINDOWING.get("window_size", 180) # Size of the
    min_spikes=CONFIG_WINDOWING.get("min_spikes", 3) # Minimum number of spikes in a window to be considered for training
    MIN_DETECTION_OFFSET=CONFIG_WINDOWING.get("min_detection_offset", 20) # Minimum time (in ms) after the GT event that the network should spike
    MEAN_DETECTION_OFFSET=CONFIG_WINDOWING.get("mean_detection_offset", 20) # Mean time (in ms) after the GT event that the network should spike
    MAX_DETECTION_OFFSET=CONFIG_WINDOWING.get("max_detection_offset", 50) # Maximum time (in ms) after the GT event that the network should spike to be considered a correct detection
    top_channels=CONFIG_WINDOWING.get("top_channels", 8) # Number of channels to keep based on ripple power
    recalculate_ripple_power=CONFIG_WINDOWING.get("recalculate_ripple_power", False) # Whether to recalculate ripple power for channel selection

    # Split the Input Data and Ground Truth into Windows
    windowed_input_data = []    # Input Data Windows
    windowed_gt = []        # Ground Truth Windows (spike time if HFO, -1 if no HFO)
    filtered_windows=[] 
    ripple_ids=[]
    power_windows=[]
    total_windows_count = 0
    skipped_hfo_count = 0   # Counts the nº of skipped HFOs due to no input activations
    total_hfos=0
    would_be_non_ripple=0
    hfo_too_late=0


    ripple_power=calculate_ripple_power(DATA_PATH, recalculate=recalculate_ripple_power, save_path=spikified_path,
                                        sessions=sessions, reader=reader, reader_kwargs=reader_kwargs)


    # LOAD THE DATA
    # Iterate over the datasets
    dataset_id = 0
    for dataset in sessions:
        print(f"Processing dataset: {dataset}")

        # Load the spikified data, ripple timestamps, and filtered data
        dataset_npz=np.load(os.path.join(spikified_path, f"{dataset}.npz"))
        spikified=dataset_npz['spikified']
        ripples_ms=dataset_npz['gt']
        filtered=dataset_npz['filtered']

        ripple_power_dataset=ripple_power[ripple_power["dataset"]==dataset]
        power_per_channel=[ripple_power_dataset[f"{i}"].values[0] for i in range(spikified.shape[1])]
        
        # Filter channels based on ripple power
        top_channels_indices=np.argsort(power_per_channel)[-top_channels:]

        if peak_power:
            power_dataset=np.load(os.path.join(spikified_path, f"{dataset}_ripple_power.npz"))["ripple_power"] # 4 kHz ripple power for all channels
            power_dataset = power_dataset[:, top_channels_indices]


        spikified=spikified[:, top_channels_indices, :]
        filtered=filtered[:, top_channels_indices]
        print(f"Loaded spikified data shape: {spikified.shape}, GT shape: {ripples_ms.shape}, Filtered shape: {filtered.shape}")

        downsample_factor=filtered.shape[0]//spikified.shape[0]
        
        downsample_factor_power=power_dataset.shape[0]//spikified.shape[0] if peak_power else None

        # Load the dataset
        # EXTRACT FRACTIONS OF THE DATA
        fraction=CONFIG_WINDOWING.get("fraction", (0,1))
        beginning_step=int(fraction[0]*spikified.shape[0])
        end_step=int(fraction[1]*spikified.shape[0])

        ripples_in_fraction=[]
        for ripple in ripples_ms:
            ripple_start, ripple_end = ripple
            if ripple_start <= int(end_step) and ripple_end >= int(beginning_step):
                adjusted_start = max(0, ripple_start - beginning_step)
                adjusted_end = min(end_step - beginning_step, ripple_end - beginning_step)
                ripples_in_fraction.append([adjusted_start, adjusted_end])
        ripples_in_fraction = np.array(ripples_in_fraction, dtype=np.int32).reshape(-1, 2)

        print("Ripples in Fraction: ", ripples_in_fraction.shape)
        for channel in range(spikified.shape[1]):
            curr_ripple_id = 0
            spikified_channel = spikified[beginning_step:end_step, channel, :]
            filtered_channel= spikify.decimation_downsampling(filtered[:,channel], downsample_factor)
            power_channel=spikify.decimation_downsampling(power_dataset[:, channel], downsample_factor_power) if peak_power else None
            for i in range(0, spikified_channel.shape[0], WINDOW_SHIFT):
                left, right = i, i+WINDOW_SIZE
                # Get the current input window
                spikified_window = spikified_channel[left:right, :]
                filtered_window = filtered_channel[left:right]
                if peak_power:
                    power_window=power_channel[left:right]

                # Increment the total windows count
                total_windows_count += 1

                # Check if the current window is smaller than the expected size
                if filtered_window.shape[0] < WINDOW_SIZE or spikified_window.shape[0] < WINDOW_SIZE:
                    # If the current window is smaller than the expected size, break the loop
                    log(f"[WARNING] Current window [{left}, {right}] is smaller than the expected size. Breaking the loop...")
                    break

                # OPTIMIZATION STEP: Skip windows with no activations - The gradient will be zero 
                if np.sum(spikified_window) < min_spikes:
                    # print(f"Window [{left}:{right}] has no Input activations. Skipping...")
                    cur_gt_time=[-1, -1]    # Default value for Spike Time
                    if curr_ripple_id < ripples_in_fraction.shape[0]:
                        cur_gt_time =  ripples_in_fraction[curr_ripple_id]  
                    if (cur_gt_time[1] >= left) and (cur_gt_time[0] <= right):
                        if cur_gt_time[1] <= right:
                            log(f"[WARNING] Window [{left}:{right}] has a GT event at {cur_gt_time} and only {np.sum(spikified_window)} input activations. Skipping...")
                            # Update the curr_gt_idx to the next GT event
                            skipped_hfo_count += 1
                        # curr_ripple_id += 1
                    continue   

                curr_gt = -1    # Default value for Spike Time (no HFO)
                curr_ripple=-1
                # Check if the current GT event is within the current window
                while curr_ripple_id< ripples_in_fraction.shape[0]-1 and  ripples_in_fraction[curr_ripple_id][1] < left:
                    # Ripple ends before the window starts → skip it
                    curr_ripple_id += 1
                
                if curr_ripple_id >=  ripples_in_fraction.shape[0]:
                    curr_ripple_id= ripples_in_fraction.shape[0]-1
            
                # No ripples in this session: every window is a non-ripple window
                cur_gt_time = ripples_in_fraction[curr_ripple_id] if ripples_in_fraction.shape[0] else [-1, -1]

                if (cur_gt_time[1] >= left) and (cur_gt_time[0] <= right):
                    
                    '''
                        Window overlaps with the current GT event 
                        Check if the GT event starts within the window and if it ends within the window.
                        If it starts before the window, we cannot be sure if the network should spike or not, so we skip it. 
                        If it ends after the window, we see if there is enough time for detection (MAX_DETECTION_OFFSET) and if not we skip it as well.
                    '''
                    ripple_start, ripple_end = cur_gt_time

                     # Ensure we don't go out of bounds of the power channel
                    if peak_power:
                        end_idx = min(ripple_end, power_channel.shape[0])
                        if ripple_start < end_idx:
                            peak_idx = ripple_start + np.argmax(power_channel[ripple_start:end_idx])
                        else:
                            peak_idx = ripple_start
                        # 2. Check if the global peak falls inside the current window
                        if left <= peak_idx < right:
                            # The peak is in this window! Assign the GT spike exactly at the peak
                            if peak_idx <= right-MAX_DETECTION_OFFSET and peak_idx >= left+MIN_DETECTION_OFFSET:
                                log(f"[INFO] Window [{left}:{right}] has a GT event with peak at {peak_idx}. Assigning GT spike at the peak.")
                                relative_spike_time = peak_idx - left
                                curr_gt = int(relative_spike_time)
                                curr_ripple = curr_ripple_id + dataset_id
                            else:
                                log(f"[WARNING] Window [{left}:{right}] has a GT event with peak at {peak_idx}, but it's too close to the window edge for reliable detection. Skipping...")
                                hfo_too_late+=1
                                continue
                        else:
                            # The ripple's peak is in a different window.
                            # Skip this window so we don't train the network to ignore the ripple's edges
                            # OR falsely fire when the peak isn't present
                            would_be_non_ripple+=1
                            continue    
                    else:
                        if ripple_start<left:
                            #TODO: Check if the GT event starts before the window starts 
                            # THIS IS DEBUGGING
                            log(f"[WARNING] GT event {cur_gt_time} starts before the window [{left}:{right}]. Skipping...")
                            would_be_non_ripple+=1
                            continue
                        if ripple_start + MAX_DETECTION_OFFSET<=right: # If the GT event is completely within the current window
                            '''The Network should predict the HFO -> Calculate the spike time
                            Let's assume the network should spike at the end of the relevant event. We have no way of knowing
                            the exact end time, so we use the mean duration of the event to calculate the spike time.
                            '''
                            avg_spike_time = ripple_start +  MEAN_DETECTION_OFFSET # The network should spike at the end of the relevant event
                            
                            # Subtract the left offset to get the spike time in the current window
                            relative_spike_time = avg_spike_time - left

                            # relative_spike_time//=factor
                            curr_gt = int(relative_spike_time)   # Update the curr_gt value
                            
                            curr_ripple=curr_ripple_id+dataset_id
                        else: # Added now - if it does not work remove later
                            hfo_too_late+=1
                            continue    

                # Append the current window    
                ripple_ids.append(curr_ripple)
                windowed_input_data.append(spikified_window)            
                # Append the current GT Spike Time to the windowed GT
                windowed_gt.append(curr_gt)
                filtered_windows.append(filtered_window)
                power_windows.append(power_window) if peak_power else None
            total_hfos+=ripples_in_fraction.shape[0]
        dataset_id+= ripples_in_fraction.shape[0]

    # Convert to numpy array
    ripple_ids=np.array(ripple_ids,dtype=np.int32)
    filtered_windows=np.array(filtered_windows, dtype=np.float32)
    windowed_input_data = np.array(windowed_input_data)
    windowed_gt = np.array(windowed_gt, dtype=np.float32)
    removed_windows = total_windows_count - windowed_input_data.shape[0]

    print(f"Removed {removed_windows}/{total_windows_count} ({round((removed_windows / total_windows_count)*100, 2)}%) windows with no input activations")
    print(f"Skipped {skipped_hfo_count} HFOs due to no input activations")
    print(f"Total HFOs (theoretical): {total_hfos}")
    print("Windowed Input Data Shape: ", windowed_input_data.shape)
    print("Windowed GT Shape: ", windowed_gt.shape)
    print("Filtered Windows Shape: ", filtered_windows.shape)
    print("TOTAL WINDOWS SKIPPED DUE TO RIPPLE STARTING BEFORE WINDOW: ", would_be_non_ripple)
    print("TOTAL HFOs SKIPPED DUE TO HFO ENDING TOO LATE: ", hfo_too_late)
    
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        save_dict = {
            "windowed": windowed_input_data,
            "windowed_gt": windowed_gt,
            "filtered_windows": filtered_windows,
            "ripple_ids": ripple_ids,
        }

        if peak_power:
            save_dict["power_windows"] = power_windows

        np.savez(os.path.join(save_path, filename), **save_dict)
        print(f"Saved windowed data to {save_path}")
    if peak_power:
        return  windowed_input_data, windowed_gt, filtered_windows, ripple_ids, power_windows
    else:
        return  windowed_input_data, windowed_gt, filtered_windows, ripple_ids




if __name__== "__main__":
    # Folder containing one subfolder per session (default: where data/download_liset_data.py downloads to)
    DATA_PATH = Liset_Lab_Reader.DEFAULT_DATA_PATH
    spikified_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_spikified")
    save_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "windowed_data")
    peak_power=True
    filename=f"windowed_training_peak.npz" if peak_power else f"windowed_training.npz"
    make_windows_training(DATA_PATH, spikified_path, DEFAULT_CONFIG_WINDOWING, save_path, filename, peak_power=peak_power)