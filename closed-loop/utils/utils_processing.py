"""
Real-time signal-processing helpers used by TestApp (Test_App_OE.py):
streaming ring-buffer filtering, bandpass filtering, and the UP/DOWN spike
encoding logic applied to incoming LFP samples during closed-loop runs.
"""

import numpy as np
from scipy.signal import butter, filtfilt, decimate, lfilter_zi,lfilter
from collections import deque
import matplotlib.pyplot as plt



def extract_spikes_downsample(spike_train, factor):
    """
    Downsamples a binary (UP/DOWN) spike train from original_freq to target_freq
    keeping at most 1 spike per ms. Chooses the direction with more spikes in each window.
    """
   
    n_samples = spike_train.shape[0]
    n_bins = n_samples // factor
    
    # Trim excess samples if needed
    if n_samples % factor != 0:
        spike_train = spike_train[:n_bins * factor]
    
    # Reshape to (n_bins, factor, 2)
    reshaped = spike_train.reshape(n_bins, factor, 2)
    
    # Sum UP and DOWN spikes within each bin
    # Optimization: Summing directly is fast, but we can check max directly if needed.
    # Current approach is fine for accuracy.
    sums = reshaped.sum(axis=1)
    up_sum = sums[:, 0]
    down_sum = sums[:, 1]
    
    # Allocate result array
    result = np.zeros((n_bins, 2), dtype=int)
    
    # Assign dominant spike direction
    # Optimization: Use where to avoid double indexing
    diff = up_sum - down_sum
    result[diff > 0, 0] = 1
    result[diff < 0, 1] = 1
    
    return result

    
class BaselineCalculator:
    def __init__(self, downsampled_fs, window_size, sample_ratio, scaling_factor, max_duration_sec=10.0, plot=False,percentile=False,verbose=False,adapt_threshold=False,overlap=0):
        self.fs = downsampled_fs
        self.window_size = window_size
        self.sample_ratio = sample_ratio
        self.scaling_factor = scaling_factor
        self.max_duration_sec = max_duration_sec
        self.plot = plot
        self.verbose = verbose
        self.buffer = []
        self.threshold = None
        self.adapt_threshold = adapt_threshold  # If True, will adapt threshold after each calculation
        self.calculated = False
        self.max_min_amplitudes = []  # Stores (max, min) for each window
        self.percentile=percentile
        self.thresholds_check=np.linspace(0, 100, 21)  # 0% to 100% in 10% increment
        self.threshold_flags = {i:False for i in self.thresholds_check}
        self.max_buffersize = int(self.max_duration_sec * self.fs)
        
        # Overlap in seconds (or fraction of max_duration_sec if < 1.0)
        if 0 < overlap < 1:
            self.overlap_samples = int(overlap * self.max_buffersize)
        else:
            self.overlap_samples = int(overlap * self.fs)  # assume seconds

    def update(self, new_samples):
        # if self.calculated:
        #     return  # No more updates after calculation
        self.buffer.extend(new_samples)

        percent_full = (len(self.buffer) / (self.fs * self.max_duration_sec)) * 100
        
        for threshold in self.thresholds_check:
            if percent_full >= threshold and not self.threshold_flags[threshold]:
                if self.verbose:
                    print(f"Buffer reached {threshold}% : {len(self.buffer)}/{self.fs*self.max_duration_sec} samples")
                self.threshold_flags[threshold] = True
        # Check if we have enough data
        if len(self.buffer) >= int(self.max_duration_sec * self.fs):
            # print(f"Max buffer size reached: {self.max_buffersize}")
            self._calculate_threshold()
            self.calculated = True
            if self.adapt_threshold:
                # Keep overlap for next round
                self.buffer = self.buffer[-self.overlap_samples:]
                self.threshold_flags = {i: False for i in self.thresholds_check}
                # self.calculated = False  # Allow continuous adaptation
            else:
                return
            

    def _calculate_threshold(self):
        signal = np.array(self.buffer[:int(self.max_duration_sec * self.fs)])
        times = np.arange( 0,len(signal)) / self.fs
        duration = times[-1]

        num_windows = int(np.ceil(duration / self.window_size))
        max_min_amplitude = np.zeros((num_windows, 2))
        variation=np.zeros((num_windows,1))
        for i, start in enumerate(np.arange(0, duration, self.window_size)):
            end = start + self.window_size # TODO - WINDOW SIZE MIGHT BE WRONG...
            idx = np.where((times >= start) & (times < end))[0]
            if len(idx) == 0:
                continue
            max_amp = np.max(signal[idx])
            min_amp = np.min(signal[idx])
            max_min_amplitude[i, 0] = max_amp
            max_min_amplitude[i, 1] = min_amp
            variation[i] = abs(max_amp - min_amp) 
            
        self.max_min_amplitudes = max_min_amplitude
        if not self.percentile:
            chosen_samples = max(int(np.round(num_windows * self.sample_ratio)), 1)
            threshold_variation=np.mean(np.sort(variation[:,0])[:chosen_samples])
            self.threshold=threshold_variation*self.scaling_factor
            # print("Threshold Calculated - ",self.threshold)
        else:
            threshold_percentile = np.percentile(max_min_amplitude[:,0], self.percentile)
            self.threshold=threshold_percentile*self.scaling_factor
            # print("Threshold Calculated - ",self.threshold)
            # print(f"Threhsold Calculated - {self.threshold:.3f}")
        # self.calculated = True

        if self.plot:
            plt.hist(max_min_amplitude[:, 0], bins=20, alpha=0.5, label='Max')
            plt.hist(max_min_amplitude[:, 1], bins=20, alpha=0.5, label='Min')
            plt.axvline(threshold_variation* self.scaling_factor, color='r', label='Threshold Up')
            plt.legend()
            plt.show()

    def get_threshold(self):
        return self.threshold

    def get_amplitudes(self):
        return np.array(self.max_min_amplitudes)

    def is_ready(self):
        return self.calculated

class SignalProcessor_nobuffer:
    def __init__(self, fs=40000, lowcut=100, highcut=250, target_fs=1000,
                 num_samples=20, apply_filter=True, keep_rest=True, refractory_period=0,tolerance_ms=10):
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.target_fs = target_fs
        self.downsample_factor = int(self.fs / self.target_fs)

        # --- IMPORTANT: filter designed for target_fs ---
        self.b, self.a = butter(N=4, Wn=[lowcut, highcut], btype='bandpass', fs=self.fs)
        self.zi = lfilter_zi(self.b, self.a) * 0
        self.apply_filter = apply_filter
        self.keep_rest = keep_rest
        self.num_samples = num_samples + tolerance_ms*(self.target_fs/1000) # add tolerance samples to make sure we have enough after DAQ

        self.samples_needed_for_processing = self.num_samples * self.downsample_factor

        self.refractory_samples=int(refractory_period * self.fs)  # Convert refractory period from seconds to samples

        # --- Internal buffer for leftover data ---
        self.internal_buffer = np.empty(0)

    def process(self, signal):
        """
        Process a new chunk of signal data, handling leftovers from previous calls.
        Returns a filtered and downsampled signal.
        """

        if self.keep_rest:
                MAX_BUFFER = 5 * self.samples_needed_for_processing  # e.g. allow 5 chunks max
                
                # Add new data to buffer
                self.internal_buffer = np.concatenate((self.internal_buffer, signal))
                excess = self.internal_buffer.shape[0]%self.downsample_factor # remainder samples that don't fit into a full downsampled chunk
                samples_to_process=self.internal_buffer.shape[0]//self.downsample_factor # number of complete downsampled chunks
                # If we're falling behind, drop old data
                
                if self.internal_buffer.shape[0] > MAX_BUFFER:
                    self.internal_buffer = self.internal_buffer[-MAX_BUFFER:]
                    print("Warning: Dropping old samples to keep up with processing.")
                if samples_to_process > self.num_samples:
                    chunk_to_process=self.internal_buffer[:self.num_samples*self.downsample_factor]
                    self.internal_buffer=self.internal_buffer[self.num_samples*self.downsample_factor:]
                else:
                    if excess !=0:
                        # Make sure buffer length is multiple of downsample factor
                        chunk_to_process = self.internal_buffer[:-excess]
                        self.internal_buffer = self.internal_buffer[-excess:]
                    else:
                        # Process everything, clear buffer
                        chunk_to_process = self.internal_buffer
                        self.internal_buffer = np.empty(0, dtype=self.internal_buffer.dtype)
        else:
            chunk_to_process = signal

        # Step 2: Filter before downsampling
        if self.apply_filter:
            filtered, self.zi = lfilter(self.b, self.a, chunk_to_process, zi=self.zi)
        else:
            filtered = chunk_to_process
        

        return filtered

    def downsample(self, signal):
        """Downsamples the signal."""
        return signal[::self.downsample_factor]

    def up_down_spikes(self, filtered, threshold, value=None):
        """Detect up/down spikes in the processed signal."""
   
        spikified = np.zeros((len(filtered), 2))
        if value is None:
            value = filtered[0]
        if self.refractory_samples == 0:
            refractory_period = 1
        else:
            refractory_period = self.refractory_samples

        i = 0
        while i < len(filtered):
            delta = filtered[i] - value
            if delta >= threshold:
                spikified[i, 0] = 1
                value = filtered[i]
                i += refractory_period
            elif delta <= -threshold:
                spikified[i, 1] = 1
                value = filtered[i]
                i += refractory_period
            else:
                i += 1

        # Cap to first 20 detections
        spikified=extract_spikes_downsample(spikified,self.downsample_factor)
        
        if spikified.shape[0] > self.num_samples:
            spikified = spikified[:self.num_samples, :]
        return spikified, value

    def convert_to_spike_times(self, spikified):
        """
        Converts the spikified array [n_samples, 2] into neuron IDs representing timesteps.
        """
        ids_col0 = np.where(spikified[:, 0] == 1)[0]  # UP SPIKES
        ids_col1 = np.where(spikified[:, 1] == 1)[0] + self.num_samples  # DN SPIKES
        ids = np.concatenate((ids_col0, ids_col1))
        return ids
    
    def reset(self):
        """Resets the filter state and the internal buffer."""
        self.zi = lfilter_zi(self.b, self.a) * 0
        self.internal_buffer = np.empty(0)
        print("Processor state has been reset.")
