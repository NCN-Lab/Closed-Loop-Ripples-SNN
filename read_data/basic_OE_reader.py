###########################################################################################
#                                                                                         #
#                         Developed by: Pedro Félix Alves                                 #
#                           Contact: pedrofelixalves@gmail.com                            #
#                                                                                         #
###########################################################################################

"""
OpenEphys_Reader: reads raw Open Ephys binary recordings.

Expected layout (the standard GUI output; the oebin is searched for, so older layouts without a
"Record Node" folder also work):

    <data_path>/<name>/
        Record Node <id>/
            settings.xml
            experiment<e>/recording<r>/
                structure.oebin                      <- channel names, sample rate, bit_volts
                continuous/<stream>/continuous.dat   <- int16 interleaved samples
                continuous/<stream>/timestamps.npy   (optional)

Channel numbering:
  - ``structure.oebin`` gives the raw column order of the .dat ("CH1".."CH32", then "ADC1"..).
  - The shank grouping comes from a channel map (``channel_map`` argument, default
    ``read_data/default_channel_map.csv``, the probe layout used in our recordings).
  - The first ADC channel is the default TTL channel (SNN detections / light stimulation).

Specific behaviour:
  - TTL events are extracted from ``ttl_channel`` into ``self.snn_predicts`` (see ``get_ttls``).
  - If no manual annotations are found, ripples are annotated automatically ("stark2014").
"""

import glob
import json
import os
import re

import numpy as np
import pandas as pd

from . import read_aux
from .basic_reader import LFPs_Reader

DEFAULT_CHANNEL_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "default_channel_map.csv")


def build_channel_table(channel_names, channel_map=None):
    """
    Build the reader channel table from the raw channel names and an optional channel map.

    Parameters
    ----------
    channel_names : list of str
        Names of the .dat columns in raw order (e.g. from structure.oebin).
    channel_map : pandas.DataFrame, optional
        Output of ``read_aux.read_channel_map``; its rows are matched to the raw columns by name.

    Returns
    -------
    pandas.DataFrame (raw_idx, name, shank, type) with the mapped LFP channels first (in map order),
    then unmapped neural channels, then ADC / other channels.
    """
    raw_idx = {name: i for i, name in enumerate(channel_names)}
    rows, used = [], set()

    if channel_map is not None:
        for _, r in channel_map[channel_map["type"] == "LFP"].iterrows():
            if r["name"] not in raw_idx:
                raise ValueError(f"Channel map entry {r['name']} is not in the recording channels "
                                 f"(pass a matching 'channel_map', or channel_map=None to load without shanks).")
            rows.append({"raw_idx": raw_idx[r["name"]], "name": r["name"], "shank": r["shank"], "type": "LFP"})
            used.add(r["name"])

    for i, name in enumerate(channel_names):
        if name in used:
            continue
        kind = "ADC" if name.upper().startswith("ADC") else ("LFP" if re.match(r"CH\d+$", name) else "AUX")
        rows.append({"raw_idx": i, "name": name, "shank": np.nan, "type": kind})

    return pd.DataFrame(rows, columns=["raw_idx", "name", "shank", "type"])


class OpenEphys_Reader(LFPs_Reader):
    """
    Reader for raw Open Ephys binary recordings.

    OE-specific parameters (all other parameters are documented in ``LFPs_Reader``):
    - experiment (int): experiment number (experiment<e> folder). Default 1.
    - recording (int): recording number (recording<r> folder). Default 1.
    - recording_node (int): 1-indexed position of the "Record Node" folder (sorted by name). Default 1.
    - channel_map (str): channel map file giving the shank grouping. Default ``default_channel_map.csv``.
    - ttl_channel (int): raw 0-indexed TTL column. Default: the first ADC channel.
    """

    AUTO_ANNOTATION_FALLBACK = "stark2014"

    def __init__(self, data_path=None, name=None, shank=None, channels=None, channel_detection=None, ttl_channel=None,
                 experiment=1, recording=1, recording_node=1,
                 downsample=False, normalize=False, numSamples=False, start=0, verbose=True,
                 invert=False, stim=True, load_data=True, scale_data=False,
                 annotation_type="manual_GT", remove_artifacts=False, sampleSize=2,
                 annotation_path=None, original_fs=30000, channel_map=DEFAULT_CHANNEL_MAP):

        # OE-specific parameters (needed by _read_metadata, called from the base __init__)
        self.experiment = experiment
        self.recording = recording
        self.recording_node = recording_node

        super().__init__(data_path=data_path, name=name, shank=shank, channels=channels,
                         channel_detection=channel_detection, ttl_channel=ttl_channel,
                         downsample=downsample, normalize=normalize, numSamples=numSamples, start=start,
                         verbose=verbose, invert=invert, stim=stim, load_data=load_data, scale_data=scale_data,
                         annotation_type=annotation_type, remove_artifacts=remove_artifacts, sampleSize=sampleSize,
                         annotation_path=annotation_path, original_fs=original_fs, channel_map=channel_map)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def _find_oebin(self):
        """Locate structure.oebin for the requested record node / experiment / recording."""
        candidates = sorted(glob.glob(os.path.join(self.session_path, "**", "structure.oebin"), recursive=True))
        if not candidates:
            raise FileNotFoundError(f"No structure.oebin found under {self.session_path}")
        if len(candidates) == 1:
            return candidates[0]

        # Several recordings: pick by record node, then experiment / recording folder names
        nodes = sorted({p.split(os.sep)[len(self.session_path.split(os.sep))] for p in candidates
                        if "Record Node" in p})
        if nodes:
            node = nodes[self.recording_node - 1]
            candidates = [p for p in candidates if os.sep + node + os.sep in p]
        wanted = os.path.join(f"experiment{self.experiment}", f"recording{self.recording}", "structure.oebin")
        matches = [p for p in candidates if p.endswith(wanted)]
        if not matches:
            raise FileNotFoundError(f"No {wanted} found under {self.session_path}")
        return matches[0]

    def _read_metadata(self):
        self.oebin_file = self._find_oebin()
        with open(self.oebin_file, "r") as f:
            oebin = json.load(f)

        # Use the acquisition board stream when there are several continuous streams
        streams = oebin["continuous"]
        stream = next((s for s in streams if "acquisition_board" in s.get("folder_name", "").casefold()), streams[0])

        self.channel_num = int(stream["num_channels"])
        self.original_fs = float(stream["sample_rate"])
        channel_names = [c["channel_name"] for c in stream["channels"]]

        # Conversion factors (bit_volts is in µV for neural channels and V for ADC channels)
        neural = [c for c in stream["channels"] if not c["channel_name"].upper().startswith("ADC")]
        adc = [c for c in stream["channels"] if c["channel_name"].upper().startswith("ADC")]
        if neural:
            self.bit_volts = float(neural[0]["bit_volts"]) * 1e-6
        if adc:
            self.ttl_bit_volts = float(adc[0]["bit_volts"])

        self.dat_file = self._find_dat(stream)

        channel_map = read_aux.read_channel_map(self.channel_map) if self.channel_map else None
        self.channel_table = build_channel_table(channel_names, channel_map)

        adc_cols = self.channel_table.loc[self.channel_table["type"] == "ADC", "raw_idx"].tolist()
        self.default_ttl_channel = int(adc_cols[0]) if adc_cols else None

        if self.verbose:
            print(f"Recording has {self.channel_num} channels ({len(adc_cols)} ADC) at {self.original_fs} Hz")

    def _find_dat(self, stream):
        """Path of continuous.dat for the given oebin stream."""
        oebin_dir = os.path.dirname(self.oebin_file)
        folder = os.path.join(oebin_dir, "continuous", stream.get("folder_name", "").strip("/\\"))
        for candidate in (os.path.join(folder, "continuous.dat"), os.path.join(oebin_dir, "continuous.dat")):
            if os.path.exists(candidate):
                self.dat_folder = os.path.dirname(candidate)
                return candidate
        dat_files = glob.glob(os.path.join(folder, "*.dat"))
        if dat_files:
            self.dat_folder = folder
            return dat_files[0]
        raise FileNotFoundError(f"No continuous.dat found for {self.oebin_file}")

    # ------------------------------------------------------------------
    # TTLs -> SNN detections
    # ------------------------------------------------------------------
    def _post_load(self):
        # Optional timestamps (only used to warn about an offset)
        timestamps_file = os.path.join(self.dat_folder, "timestamps.npy")
        if os.path.exists(timestamps_file):
            self.timestamps = np.load(timestamps_file, mmap_mode="r")
            if self.verbose and self.timestamps[0] > 0:
                print(f"Note: first timestamp is {self.timestamps[0]} s (sample 0 of the .dat is used as t=0).")

        if self.ttl_data is not None:
            try:
                self.get_ttls()
            except Exception as e:
                print(f"⚠️ Error extracting TTLs: {e}")

    def get_ttls(self):
        """
        Extract TTL pulses from ``self.ttl_data`` into ``self.snn_predicts`` (samples, chunk relative).
        The TTL marks the online SNN detections (and the light stimulation in stim sessions).
        """
        if self.ttl_data is None:
            print("⚠️ No TTL channel loaded, cannot extract TTL events.")
            return
        if self.ttl_data.max() == self.ttl_data.min():
            print("⚠️ TTL signal is flat, no events.")
            self.snn_predicts = np.empty((0, 2), dtype=int)
            return

        ttl_s = read_aux.ttl_to_events(self.ttl_data, self.fs, invert=self.invert, verbose=self.verbose)
        # ttl_to_events is relative to the chunk: shift to file time before the common conversion
        self.snn_predicts = self._events_to_samples(ttl_s + self.start / self.original_fs)
