"""
Base reader class (LFPs_Reader) shared by every data-format specific reader:

    LFPs_Reader                       (this file)   format independent logic
      ├── Liset_Lab_Reader            liset_lab_reader.py   figshare / Liset-lab sessions (.dat + mapsCh.csv + info.mat)
      └── OpenEphys_Reader            basic_OE_reader.py    raw Open Ephys binary recordings (structure.oebin)
            └── Zenodo_Reader         zenodo_reader.py      the published Zenodo SWR dataset (flat OE layout)

The base class handles everything that does not depend on the file layout:
  - channel selection (shank vs. explicit channels, detection channel, TTL channel),
  - reading the selected columns of the int16 .dat file,
  - downsampling / z-scoring / scaling to Volts,
  - ground truth annotations (always converted seconds -> samples here, once),
  - automatic ripple annotation, artifact removal, filtering, spike encoding and plotting.

A subclass only has to implement ``_read_metadata`` (see its docstring) and, optionally,
override ``_manual_annotation_seconds`` / ``_detection_seconds`` / ``_post_load``.

Conventions used throughout
---------------------------
- Channel indices are ALWAYS 0-indexed columns of the raw .dat file ("raw columns"),
  whatever order they are loaded in. ``self.channels`` lists the raw columns of ``self.data``
  in column order, so ``self.data[:, i]`` is raw column ``self.channels[i]``.
- ``self.channel_table`` (pandas.DataFrame, one row per raw column, in map order) describes
  the recording: ``raw_idx``, ``name``, ``shank`` (NaN if unknown / not LFP) and ``type``
  ("LFP", "ADC", "AUX", ...). Shanks always have exactly 8 channels.
- Event arrays (``ripples_GT``, ``manual_GT``, ``snn_predicts``) have shape (n_events, 2),
  hold [start, end] SAMPLE indices at ``self.fs`` and are relative to the first loaded sample
  (``start``). Only events that start inside the loaded chunk are kept.
- The TTL / ADC channel is never part of ``self.data``; it is stored in ``self.ttl_data``.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy

from . import read_aux
from . import spikify_signal
from .auto_annotation import get_ripple_events

CHANNELS_PER_SHANK = 8
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class LFPs_Reader():
    """
    Base class for reading LFP recordings and their ripple annotations.

    Parameters
    ----------
    data_path : str
        Folder containing one subfolder per session.
    name : str
        Session (subfolder) name.
    shank : int, optional
        Load the 8 LFP channels of this shank (1-indexed), in channel-map order.
        Mutually exclusive with ``channels``. If both are None, all LFP channels are loaded.
    channels : list of int, optional
        Raw 0-indexed .dat columns to load, in this order. Mutually exclusive with ``shank``.
    channel_detection : int, optional
        Raw 0-indexed column used for automatic annotation, artifact removal and spike encoding.
        Must be one of the loaded channels. Defaults to the first loaded channel (with a warning).
    ttl_channel : int, optional
        Raw 0-indexed column of the TTL / ADC channel (stored separately in ``self.ttl_data``).
        Default is reader specific (e.g. the first ADC channel for Open Ephys, none for Liset).
    downsample : int or False
        Target sampling rate in Hz, or False to keep the original rate.
    normalize : bool
        Z-score every loaded channel.
    numSamples : int or False
        Number of samples (at the ORIGINAL rate) to load from ``start``. False loads until the end.
    start : int
        First sample (at the ORIGINAL rate) to load.
    verbose : bool
        Print progress information.
    invert : bool
        Swap rising/falling edges when extracting TTL events (active-low TTL).
    stim : bool
        Whether the TTL events drove light stimulation (enables ``remove_artifacts``).
    load_data : bool
        Load the signal. If False only metadata, duration and annotations are loaded.
    scale_data : bool
        Convert int16 values to Volts (ignored when ``normalize`` is True).
    annotation_type : str or None
        "manual_GT" to use the manual annotations, or a config name of
        ``auto_annotation.get_ripple_events`` (e.g. "stark2014") to annotate automatically on
        ``channel_detection``. The manual annotations are always kept in ``self.manual_GT``.
    remove_artifacts : float or False
        Half-width (ms) of the window interpolated around each stimulation edge. Needs ``stim``.
    sampleSize : int
        Bytes per sample in the .dat file (only int16 = 2 is supported).
    annotation_path : str, optional
        Folder where annotations are searched (default: reader specific).
    original_fs : float
        Sampling rate of the .dat file, used when the metadata does not provide one.
    channel_map : str, optional
        Path to a channel map (mapsCh.csv or channel_map.csv format) overriding the reader default.
    """

    # Automatic annotation config used when annotation_type="manual_GT" but no manual file exists.
    # None disables the fallback (overridden in OpenEphys_Reader).
    AUTO_ANNOTATION_FALLBACK = None

    def __init__(self, data_path=None, name=None, shank=None, channels=None, channel_detection=None, ttl_channel=None,
                 downsample=False, normalize=False, numSamples=False, start=0, verbose=True,
                 invert=False, stim=True, load_data=True, scale_data=False,
                 annotation_type="manual_GT", remove_artifacts=False, sampleSize=2,
                 annotation_path=None, original_fs=30000, channel_map=None):

        if data_path is None or name is None:
            raise ValueError("Both 'data_path' and 'name' must be given.")

        # ---------------- Paths ----------------
        self.data_path = data_path
        self.name = name
        self.session_path = os.path.join(data_path, name)
        if not os.path.isdir(self.session_path):
            raise FileNotFoundError(f"Session folder not found: {self.session_path}")
        self.annotation_path = annotation_path if annotation_path is not None else data_path
        self.channel_map = channel_map

        # ---------------- Options ----------------
        self.verbose = verbose
        self.shank = shank
        self.invert = invert
        self.stim = stim
        self.load_data = load_data
        self.normalize = normalize
        self.scale_data = scale_data
        self.annotation_type = annotation_type
        self.remove_artifacts = remove_artifacts
        self.numSamples = numSamples
        self.start = int(start)
        self.original_fs = original_fs
        if sampleSize != 2:
            raise ValueError("Only int16 .dat files (sampleSize=2) are supported.")
        self.sampleSize = sampleSize

        # Conversion factors (defaults for the Intan RHD2000 headstages; OE metadata overrides them)
        self.bit_volts = 0.1949999928e-6      # Volts per bit, neural channels
        self.ttl_bit_volts = 0.0001525879     # Volts per bit, ADC channels

        # Outputs filled below
        self.ripples_GT = None
        self.manual_GT = None
        self.snn_predicts = None
        self.ttl_data = None

        if self.verbose:
            print(f"Loading data from session: {name}")

        # 1. Format specific metadata: dat file, number of channels, fs, channel table
        self._read_metadata()

        # 2. Sampling rates
        self.downsample = downsample
        if downsample:
            self.downsampled_fs = downsample
            self.fs_conv_fact = self.original_fs / self.downsampled_fs
        else:
            self.downsampled_fs = self.original_fs
            self.fs_conv_fact = 1
        self.fs = self.downsampled_fs

        # 3. Channel selection
        self._select_channels(shank=shank, channels=channels,
                              channel_detection=channel_detection, ttl_channel=ttl_channel)

        # 4. Signal
        self.duration = self.get_duration()
        if self.load_data:
            self.load()

        # 5. Annotations / detections (seconds on disk -> samples here)
        self.load_gt_annotations()
        self.snn_predicts = self._events_to_samples(self._detection_seconds())

        # 6. Format specific extras (e.g. TTL extraction for raw Open Ephys)
        self._post_load()

        # 7. Artifact removal and automatic annotation (after everything is loaded)
        self.artifact_removal()
        self.get_auto_annotations()

        self._check_data()
        if self.verbose:
            print(f"✅ Loading complete! - session {name}")

    # ======================================================================
    # Hooks implemented by the subclasses
    # ======================================================================
    def _read_metadata(self):
        """
        Must set:
          self.dat_file       path to the int16 interleaved .dat file
          self.channel_num    number of interleaved channels in the .dat file
          self.original_fs    sampling rate of the .dat file (Hz)
          self.channel_table  DataFrame (raw_idx, name, shank, type), see module docstring
        May set: self.bit_volts, self.ttl_bit_volts, self.default_ttl_channel, self.default_channel_detection
        """
        raise NotImplementedError

    def _manual_annotation_seconds(self):
        """
        Return the manual annotations as an (n, 2) array in seconds, or None.
        Default: look in ``annotation_path`` for an entry whose name contains the session name
        (e.g. the session folder itself or ``events_<session>``) and read it with
        ``read_aux.load_ripple_times``.
        """
        if not os.path.isdir(self.annotation_path):
            return None
        for entry in sorted(os.listdir(self.annotation_path)):
            if self.name.casefold() in entry.casefold():
                folder = os.path.join(self.annotation_path, entry)
                if os.path.isdir(folder):
                    events = read_aux.load_ripple_times(folder, fs=self.original_fs, verbose=self.verbose)
                    if events is not None:
                        return events
        return None

    def _detection_seconds(self):
        """Return the online (SNN) detections as an (n, 2) array in seconds, or None."""
        return None

    def _post_load(self):
        """Called after the signal and annotations are loaded. Nothing to do by default."""
        return

    # ======================================================================
    # Channel handling
    # ======================================================================
    def lfp_channels(self, shank=None):
        """Raw columns of the LFP channels (of one shank if given), in channel-map order."""
        table = self.channel_table[self.channel_table["type"] == "LFP"]
        if shank is not None:
            table = table[table["shank"] == shank]
        return [int(c) for c in table["raw_idx"]]

    def _select_channels(self, shank=None, channels=None, channel_detection=None, ttl_channel=None):
        """
        Resolve which raw columns are loaded.

        - ``shank=k``     -> the 8 LFP channels of shank k, in channel-map order.
        - ``channels=[...]`` -> exactly those raw 0-indexed columns, in that order.
        - neither         -> all LFP channels, in channel-map order.
        - both            -> ValueError.
        ``channel_detection`` must be one of the selected channels; ``ttl_channel`` is kept apart.
        """
        if shank is not None and channels is not None:
            raise ValueError("Pass either 'shank' or 'channels', not both.")

        if channels is not None:
            selected = [int(c) for c in np.atleast_1d(channels)]
            bad = [c for c in selected if c < 0 or c >= self.channel_num]
            if bad:
                raise ValueError(f"Channels {bad} out of range: the recording has {self.channel_num} raw channels (0-indexed).")
        elif shank is not None:
            selected = self.lfp_channels(shank)
            if len(selected) != CHANNELS_PER_SHANK:
                available = sorted(self.channel_table["shank"].dropna().unique().astype(int).tolist())
                raise ValueError(f"Shank {shank} has {len(selected)} LFP channels in the channel map "
                                 f"(expected {CHANNELS_PER_SHANK}). Available shanks: {available}.")
        else:
            selected = self.lfp_channels()
            if not selected:
                raise ValueError("The channel map has no LFP channels; pass 'channels' explicitly.")
        self.channels = selected

        # --- TTL channel (raw column, read separately) ---
        if ttl_channel is None:
            ttl_channel = getattr(self, "default_ttl_channel", None)
        if ttl_channel is not None:
            ttl_channel = int(ttl_channel)
            if not 0 <= ttl_channel < self.channel_num:
                raise ValueError(f"ttl_channel {ttl_channel} out of range (0..{self.channel_num - 1}).")
            if ttl_channel in self.channels:
                raise ValueError(f"ttl_channel {ttl_channel} is also in the loaded channels; keep it separate.")
        self.ttl_channel = ttl_channel

        # --- Detection channel (raw column, must be loaded) ---
        if channel_detection is None:
            channel_detection = getattr(self, "default_channel_detection", None)
        if channel_detection is None:
            channel_detection = self.channels[0]
            if self.verbose:
                print(f"⚠️ No 'channel_detection' given, using the first loaded channel (raw column {channel_detection}).")
        channel_detection = int(channel_detection)
        if channel_detection not in self.channels:
            raise ValueError(f"channel_detection {channel_detection} (raw, 0-indexed) is not among the loaded channels {self.channels}.")
        self.channel_detection = channel_detection
        # Column of self.data holding the detection channel
        self.detection_idx = self.channels.index(channel_detection)

    # ======================================================================
    # Signal loading
    # ======================================================================
    def _memmap(self):
        """Memory-map the .dat file as an (n_samples, channel_num) int16 array."""
        if not os.path.exists(self.dat_file):
            raise FileNotFoundError(f".dat file not found: {self.dat_file}")
        raw = np.memmap(self.dat_file, dtype=np.int16, mode="r")
        n_samples = raw.size // self.channel_num
        if raw.size % self.channel_num and self.verbose:
            print(f"⚠️ {self.dat_file} size is not a multiple of {self.channel_num} channels; trailing bytes ignored.")
        return raw[:n_samples * self.channel_num].reshape(n_samples, self.channel_num)

    def _chunk_bounds(self, n_samples):
        """First and last (exclusive) sample to load, at the original rate."""
        if self.start >= n_samples:
            raise ValueError(f"start={self.start} is beyond the end of the recording ({n_samples} samples).")
        stop = n_samples if not self.numSamples else min(self.start + int(self.numSamples), n_samples)
        return self.start, stop

    def _read_columns(self, columns):
        """Read the given raw columns of the loaded chunk as float32, shape (n, len(columns))."""
        mm = self._memmap()
        first, stop = self._chunk_bounds(mm.shape[0])
        return np.asarray(mm[first:stop, columns], dtype=np.float32)

    def load(self):
        """Load the selected channels (and the TTL channel), then downsample / normalize / scale."""
        raw = self._read_columns(self.channels)
        self.loaded_samples = raw.shape[0]  # at the original rate
        self.data = self.clean(raw)
        self.duration = self.data.shape[0] / self.fs

        if self.ttl_channel is not None:
            ttl = self._read_columns([self.ttl_channel])
            if self.downsample:
                ttl = read_aux.downsample_data(ttl, self.original_fs, self.downsampled_fs)
            ttl = np.asarray(ttl, dtype=np.float32)[:, 0]
            if self.scale_data:
                ttl = ttl * self.ttl_bit_volts
            self.ttl_data = ttl

        if self.verbose:
            print(f"Loaded data with shape {self.data.shape} at {self.fs} Hz (raw columns {self.channels}).")

    def clean(self, raw_data=None):
        """
        Downsample, z-score (``normalize``) or scale to Volts (``scale_data``) the loaded LFP data.

        Parameters
        ----------
        raw_data : numpy.ndarray, (n_samples, n_channels) raw int16 values.

        Returns
        -------
        numpy.ndarray with the cleaned data.
        """
        data = raw_data.astype(np.float32)

        if self.downsample:
            if self.verbose:
                print("Downsampling data from %d Hz to %d Hz..." % (self.original_fs, self.downsampled_fs), end=" ")
            data = read_aux.downsample_data(data, self.original_fs, self.downsampled_fs)
            if self.verbose:
                print("Done!")

        if self.normalize:
            if self.verbose:
                print("Normalizing data...", end=" ")
            data = read_aux.z_score_normalization(data)
            if self.verbose:
                print("Done!")
        elif self.scale_data:
            data = data.astype(np.float32) * self.bit_volts  # int16 -> Volts

        return data

    def get_duration(self):
        """Duration (s) of the loaded chunk, or of the whole file when nothing is loaded yet."""
        n_samples = os.path.getsize(self.dat_file) // (self.channel_num * self.sampleSize)
        first, stop = self._chunk_bounds(n_samples)
        self.file_samples = n_samples
        return (stop - first) / self.original_fs

    # ======================================================================
    # Events
    # ======================================================================
    def _events_to_samples(self, events_s):
        """
        Convert (n, 2) [start, end] times in seconds (from the start of the file) into sample indices
        at ``self.fs``, relative to the first loaded sample. Events starting outside the chunk are dropped.
        """
        if events_s is None:
            return None
        events_s = np.asarray(events_s, dtype=float).reshape(-1, 2)
        t0 = self.start / self.original_fs
        t1 = t0 + self.duration
        events_s = events_s[(events_s[:, 0] >= t0) & (events_s[:, 0] < t1)]
        return np.round((events_s - t0) * self.fs).astype(int)

    def load_gt_annotations(self):
        """Load the manual annotations into ``self.ripples_GT`` / ``self.manual_GT`` (samples)."""
        try:
            self.manual_GT = self._events_to_samples(self._manual_annotation_seconds())
        except Exception as e:
            print(f"⚠️ Error loading annotations: {e}")
            self.manual_GT = None
        self.ripples_GT = self.manual_GT

    def get_auto_annotations(self):
        """
        Replace ``self.ripples_GT`` with automatic annotations when requested.

        - ``annotation_type="manual_GT"``: keep the manual annotations; if there are none and the reader
          defines ``AUTO_ANNOTATION_FALLBACK`` (Open Ephys), annotate automatically with that config.
        - any other string: annotate automatically with that ``get_ripple_events`` config.
        The manual annotations always stay in ``self.manual_GT``.
        """
        config = self.annotation_type
        if config is None:
            return
        if config == "manual_GT":
            if self.manual_GT is not None or self.AUTO_ANNOTATION_FALLBACK is None:
                return
            config = self.AUTO_ANNOTATION_FALLBACK
            print(f"⚠️ No manual annotations found, falling back to automatic annotation ('{config}').")

        # Detection channel signal (read it on its own if the data was not loaded)
        if hasattr(self, "data"):
            signal = self.data[:, self.detection_idx]
        else:
            signal = self.clean(self._read_columns([self.channel_detection]))[:, 0]
        try:
            info = get_ripple_events(signal, self.fs, config=config)
            self.ripples_GT = info[["start_idx", "end_idx"]].to_numpy().astype(int)
            self.annotation_source = config
        except Exception as e:
            print(f"⚠️ Error getting automatic annotations: {e}")

    # ======================================================================
    # Artifact removal
    # ======================================================================
    def artifact_removal(self):
        """
        Remove light-stimulation artifacts on the detection channel.

        For every stimulation interval in ``self.snn_predicts`` (the TTL events), the DC shift during the
        pulse is removed and the ON/OFF transitions are linearly interpolated over
        ``±remove_artifacts`` ms. Only runs when ``remove_artifacts`` and ``stim`` are set.
        """
        if not (self.remove_artifacts and self.stim):
            return
        if not hasattr(self, "data"):
            return
        if self.snn_predicts is None or len(self.snn_predicts) == 0:
            print("⚠️ No stimulation (TTL) events loaded, cannot perform artifact removal.")
            return

        channel = self.detection_idx
        fs = self.fs
        clean_data = self.data.copy().astype(np.float32)
        buffer_samp = int(self.remove_artifacts * fs / 1000)
        base_samp = int(10.0 * 1e-3 * fs)  # 10 ms baseline window on each side

        for s, e in self.snn_predicts:
            if s - base_samp < 0 or e + base_samp >= len(clean_data):
                continue

            # --- 1. Level alignment (remove the DC shift during the pulse) ---
            pre_base = clean_data[s - base_samp: s - buffer_samp, channel]
            post_base = clean_data[e + buffer_samp: e + base_samp, channel]
            if (e - buffer_samp) > (s + buffer_samp):
                stim_segment = clean_data[s + buffer_samp: e - buffer_samp, channel]
            else:  # pulse shorter than the buffer: use its centre
                mid = (s + e) // 2
                stim_segment = clean_data[mid: mid + 1, channel]
            offset = np.median(stim_segment) - (np.median(pre_base) + np.median(post_base)) / 2
            clean_data[s:e, channel] -= offset

            # --- 2. Linear interpolation across the ON and OFF transitions ---
            for edge in (s, e):
                p_start, p_end = edge - buffer_samp, edge + buffer_samp
                if p_start >= 0 and p_end < len(clean_data):
                    clean_data[p_start:p_end, channel] = np.linspace(
                        clean_data[p_start, channel], clean_data[p_end, channel], p_end - p_start)
        self.data = clean_data

    # ======================================================================
    # Summary
    # ======================================================================
    def _check_data(self):
        """Print a short summary of what was loaded."""
        if not self.verbose:
            return
        if not hasattr(self, "data"):
            print("⚠️ No data loaded.")
        for label, events in (("ground truth", self.ripples_GT),
                              ("manual ground truth", self.manual_GT),
                              ("SNN / TTL", self.snn_predicts)):
            if events is None:
                print(f"⚠️ No {label} events loaded.")
            else:
                print(f"Loaded {len(events)} {label} events.")

    # ======================================================================
    # Processing
    # ======================================================================
    def filter_data(self, data=None, bandpass=None, order=4):
        """
        Apply a Butterworth bandpass filter.

        Parameters
        ----------
        data : numpy.ndarray, optional. If None, ``self.data`` is filtered and stored in ``self.filtered_data``.
        bandpass : tuple (low, high) in Hz.
        order : int, filter order.

        Returns
        -------
        numpy.ndarray with the filtered data.
        """
        store = data is None
        if data is None:
            if not hasattr(self, "data"):
                print("⚠️ No data loaded to filter.")
                return None
            data = self.data.copy()

        filtered_data = read_aux.bandpass_filter(data, bandpass, self.fs, order)
        if store:
            self.filtered_data = filtered_data
        return filtered_data

    def encode_to_spikes(self, data=None, fs=None, time_max=20.0, overlap=0.5, adapt_threshold=True, window_size=0.10,
                         sample_ratio=0.25, scaling_factor=1.0, refractory=0.0003, factor=None, initial_value=None,
                         verbose=False, bandpass=(100, 250), order=4, filter=True):
        """
        Encode a signal into UP/DOWN spikes with ``spikify_signal``.

        If ``data`` is None, the detection channel of ``self.data`` is used and the result is stored in
        ``self.up_dn_spikes`` / ``self.threshold``. A 2D ``data`` is indexed at the detection column;
        a 1D ``data`` is used as is.

        Returns
        -------
        spikes (numpy.ndarray), thresholds
        """
        store = data is None
        if data is None:
            data = self.data.copy() if hasattr(self, "data") else None
        if fs is None:
            fs = self.fs

        signal = data[:, self.detection_idx] if np.ndim(data) > 1 else data
        filtered_data = self.filter_data(signal, bandpass=bandpass, order=order) if filter else signal

        if factor is None:
            factor = int(fs / 1000.0)  # spikes at 1000 Hz (1 ms) resolution
        self.fs_spikes = fs / factor
        spk, thr = spikify_signal.spikify_signal(
            filtered_data, fs, time_max=time_max, overlap=overlap, adapt_threshold=adapt_threshold,
            window_size=window_size, sample_ratio=sample_ratio, scaling_factor=scaling_factor,
            refractory=refractory, factor=factor, initial_value=initial_value, verbose=verbose,
        )

        if store:
            self.up_dn_spikes = spk
            self.threshold = thr
        return spk, thr

    # ======================================================================
    # Plotting
    # ======================================================================
    def plot_all(self, ch=None, offset=0, filtered=None, title='Overview', window=None, spikes=False,
                 predictions=None, predictions_label="Offline SNN", ax=None):
        """
        Plot the data with overlays for:
        - ground truth ripples (yellow)
        - online SNN / TTL detections (red, ``self.snn_predicts``)
        - optional extra predictions, e.g. an offline SNN run (purple lines)

        Parameters
        ----------
        ch : int or list of int, optional
            Column(s) of ``self.data`` to plot (default: the detection channel).
        offset : float, optional
            Vertical offset between channels.
        filtered : tuple (low, high), optional
            Also plot the bandpass filtered signal in a second row.
        title : str, optional
        window : tuple (start, end), optional
            Time window in seconds to plot.
        spikes : bool, optional
            Plot ``self.up_dn_spikes`` (call ``encode_to_spikes`` first) in an extra row.
        predictions : array-like, optional
            Detection times in seconds (relative to the loaded chunk), drawn as ticks along the top of each row.
        predictions_label : str, legend label of ``predictions``.
        ax : array of matplotlib axes to draw into (one per row); a new figure is created if None.

        Returns
        -------
        The array of axes.
        """
        if ch is None:
            ch = [self.detection_idx]
        elif isinstance(ch, int):
            ch = [ch]

        start_idx, end_idx = 0, self.data.shape[0]
        if window is not None:
            start_idx, end_idx = int(window[0] * self.fs), int(window[1] * self.fs)
        time = np.arange(start_idx, end_idx) / self.fs
        data_slice = self.data[start_idx:end_idx, ch]
        filtered_slice = None
        if filtered is not None:
            filtered_slice = read_aux.bandpass_filter(self.data[:, ch], filtered, self.fs, order=4)[start_idx:end_idx]

        show_spikes = spikes and hasattr(self, "up_dn_spikes")
        n_rows = 1 + (filtered_slice is not None) + show_spikes
        new_figure = ax is None
        if new_figure:
            fig, ax = plt.subplots(nrows=n_rows, ncols=1, figsize=(15, 2.5 + 2 * n_rows), sharex=True, squeeze=False)
            ax = ax[:, 0]
        ax = np.atleast_1d(ax)
        ax[0].set_title(title)
        ax[-1].set_xlabel("Time (s)")
        ax[0].set_ylabel("Amplitude")

        palette = plt.get_cmap("tab20")
        for i, ch_idx in enumerate(ch):
            color = "darkgray" if i == 0 else palette(i)
            ax[0].plot(time, deepcopy(data_slice[:, i]) + i * offset, color=color, lw=1.2, label=f"Raw col {self.channels[ch_idx]}")
            if filtered_slice is not None:
                ax[1].plot(time, filtered_slice[:, i] + i * offset, color=color, lw=1.2)

        if show_spikes:
            spike_time = np.arange(self.up_dn_spikes.shape[0]) / self.fs_spikes
            mask = (spike_time >= time[0]) & (spike_time <= time[-1])
            spike_data = self.up_dn_spikes[mask]
            spike_time = spike_time[mask]
            ax[-1].vlines(spike_time[spike_data[:, 0] == 1], 0.5, 1.0, color="red", lw=0.6, label="UP")
            ax[-1].vlines(spike_time[spike_data[:, 1] == 1], -1.0, -0.5, color="blue", lw=0.6, label="DOWN")
            ax[-1].set_ylim(-1.2, 1.2)
            ax[-1].set_yticks([-0.75, 0.75])
            ax[-1].set_yticklabels(["DOWN", "UP"])

        def plot_intervals(intervals, color, label):
            intervals = np.asarray(intervals)
            intervals = intervals[(intervals[:, 1] > start_idx) & (intervals[:, 0] < end_idx)]
            for i, r in enumerate(intervals):
                for ax_i in ax:
                    ax_i.axvspan(r[0] / self.fs, r[1] / self.fs, color=color, alpha=0.3, label=label if i == 0 else "")

        if self.ripples_GT is not None and len(self.ripples_GT):
            plot_intervals(self.ripples_GT, "yellow", "Ground truth")
        if self.snn_predicts is not None and len(self.snn_predicts):
            plot_intervals(self.snn_predicts, "red", "Online SNN / TTL")
        if predictions is not None:
            predictions = np.asarray(predictions, dtype=float)
            predictions = predictions[(predictions >= time[0]) & (predictions <= time[-1])]
            for ax_i in ax:
                y0, y1 = ax_i.get_ylim()
                ax_i.vlines(predictions, y1 - 0.12 * (y1 - y0), y1, color="purple", lw=1.5, label=predictions_label)
                ax_i.set_ylim(y0, y1)

        handles, labels = ax[0].get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax[0].legend(unique.values(), unique.keys(), loc="upper right")
        ax[0].grid(True, alpha=0.3)
        ax[0].set_xlim(time[0], time[-1])
        if new_figure:
            plt.tight_layout()
            plt.show()
        return ax
