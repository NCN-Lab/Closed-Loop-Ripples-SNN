###########################################################################################
#                                                                                         #
#                         Developed by: Pedro Félix Alves                                 #
#                           Contact: pedrofelixalves@gmail.com                            #
#                                                                                         #
###########################################################################################

"""
Zenodo_Reader: reads the published Zenodo SWR dataset (built by zenodo_export/build_dataset.py).

Layout:

    <data_path>/
        sessions.csv                  one row per session (animal, stim, channels, ...)
        <Session>/
            structure.oebin           Open Ephys metadata (channel names, fs, bit_volts)
            continuous.dat            int16 interleaved samples (32 LFP + ADC channels)
            channel_map.csv           OE_channel, channel_name, shank, channel_type (shank order)
            events/
                events_selected_manually.txt   manual ripple annotations, seconds
                events_SNN.txt                 online SNN detections (TTL edges), seconds

It is an Open Ephys recording with a flatter layout, so it reuses ``OpenEphys_Reader``. Differences:
  - ``sessions.csv`` fills ``channel_detection`` (``Channel``), ``ttl_channel`` (``TTL_Channel``) and
    ``stim`` (``Stim``) unless they are passed explicitly. Both channel columns are 1-indexed raw .dat
    columns (e.g. Channel=16 -> raw column 15 = CH16), regardless of the shank order of channel_map.csv.
  - The SNN detections are read from ``events_SNN.txt`` (already extracted from the TTL channel);
    ``get_ttls`` is still available but not called.
  - No automatic-annotation fallback: every session has manual annotations.
"""

import os

import numpy as np
import pandas as pd

from .basic_OE_reader import OpenEphys_Reader


class Zenodo_Reader(OpenEphys_Reader):
    """
    Reader for the Zenodo SWR dataset.

    Zenodo-specific behaviour (all parameters are documented in ``LFPs_Reader`` / ``OpenEphys_Reader``):
    - data_path (str): dataset root (the folder containing sessions.csv).
    - channel_detection / ttl_channel / stim: default to the values in sessions.csv.
    - channel_map (str): default ``<session>/channel_map.csv``.
    - annotation_path (str): default ``<session>/events``.
    The session metadata row is available as ``self.metadata`` (dict).
    """

    AUTO_ANNOTATION_FALLBACK = None

    def __init__(self, data_path=None, name=None, shank=None, channels=None, channel_detection=None, ttl_channel=None,
                 downsample=False, normalize=False, numSamples=False, start=0, verbose=True,
                 invert=False, stim=None, load_data=True, scale_data=False,
                 annotation_type="manual_GT", remove_artifacts=False, sampleSize=2,
                 annotation_path=None, original_fs=30000, channel_map=None):

        if data_path is None or name is None:
            raise ValueError("Both 'data_path' (dataset root) and 'name' must be given.")

        # --- Session metadata from sessions.csv ---
        sessions_csv = os.path.join(data_path, "sessions.csv")
        if not os.path.exists(sessions_csv):
            raise FileNotFoundError(f"sessions.csv not found in {data_path}; is this the Zenodo dataset root?")
        table = pd.read_csv(sessions_csv, dtype=str)
        rows = table[table["Session"] == name]
        if rows.empty:
            raise ValueError(f"Session {name} not in {sessions_csv}. Available: {table['Session'].tolist()}")
        self.metadata = rows.iloc[0].to_dict()

        # Explicit arguments win over sessions.csv (1-indexed columns -> raw 0-indexed).
        # The detection channel is applied in _select_channels, once the loaded channels are known.
        self._csv_detection = int(self.metadata["Channel"]) - 1
        if ttl_channel is None:
            ttl_channel = int(self.metadata["TTL_Channel"]) - 1
        if stim is None:
            stim = str(self.metadata["Stim"]).strip().upper() == "TRUE"

        session_path = os.path.join(data_path, name)
        super().__init__(data_path=data_path, name=name, shank=shank, channels=channels,
                         channel_detection=channel_detection, ttl_channel=ttl_channel,
                         downsample=downsample, normalize=normalize, numSamples=numSamples, start=start,
                         verbose=verbose, invert=invert, stim=stim, load_data=load_data, scale_data=scale_data,
                         annotation_type=annotation_type, remove_artifacts=remove_artifacts, sampleSize=sampleSize,
                         annotation_path=annotation_path if annotation_path is not None else os.path.join(session_path, "events"),
                         original_fs=original_fs,
                         channel_map=channel_map if channel_map is not None else os.path.join(session_path, "channel_map.csv"))

    def _select_channels(self, shank=None, channels=None, channel_detection=None, ttl_channel=None):
        """
        Same as ``LFPs_Reader._select_channels``, but when no detection channel was passed, the
        sessions.csv channel is used if it is among the loaded channels (e.g. all channels, or its shank);
        otherwise the base default (first loaded channel) applies.
        """
        if channel_detection is None:
            selected = (list(np.atleast_1d(channels).astype(int)) if channels is not None
                        else self.lfp_channels(shank) if shank is not None else self.lfp_channels())
            if self._csv_detection in selected:
                channel_detection = self._csv_detection
        super()._select_channels(shank=shank, channels=channels,
                                 channel_detection=channel_detection, ttl_channel=ttl_channel)

    # ------------------------------------------------------------------
    # Flat layout: structure.oebin and continuous.dat at the session root
    # ------------------------------------------------------------------
    def _find_oebin(self):
        path = os.path.join(self.session_path, "structure.oebin")
        if not os.path.exists(path):
            raise FileNotFoundError(f"structure.oebin not found in {self.session_path}")
        return path

    def _find_dat(self, stream):
        path = os.path.join(self.session_path, "continuous.dat")
        if not os.path.exists(path):
            raise FileNotFoundError(f"continuous.dat not found in {self.session_path}")
        self.dat_folder = self.session_path
        return path

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _manual_annotation_seconds(self):
        path = os.path.join(self.annotation_path, "events_selected_manually.txt")
        if not os.path.exists(path):
            print(f"⚠️ Manual annotations not found: {path}")
            return None
        return np.loadtxt(path, dtype=float, ndmin=2)[:, :2]

    def _detection_seconds(self):
        path = os.path.join(self.session_path, "events", "events_SNN.txt")
        if not os.path.exists(path):
            print(f"⚠️ SNN detections not found: {path}")
            return None
        return np.loadtxt(path, dtype=float, ndmin=2)[:, :2]

    def _post_load(self):
        """SNN detections come from events_SNN.txt: do not re-extract them from the TTL channel."""
        return
