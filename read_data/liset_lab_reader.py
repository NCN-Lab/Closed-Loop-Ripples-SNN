###########################################################################################
#                                                                                         #
#                         Developed by: Pedro Félix Alves                                 #
#                           Contact: pedrofelixalves@gmail.com                            #
#                                                                                         #
###########################################################################################

"""
Liset_Lab_Reader: reads Liset-lab style sessions, i.e. the figshare "cnn-ripple-data" sessions
(https://figshare.com/projects/cnn-ripple-data/117897) used for training, and recordings exported
in the same format (e.g. the Calb_* sessions).

Expected layout (download it with ``data/download_liset_data.py``):

    <data_path>/<name>/
        <something>.dat   int16 interleaved samples (amplifier.dat / lfp.dat / any single .dat)
        info.mat          sampling rate ("fs" or "neurosparkmat.sf"), dead channels, layers
        mapsCh.csv        channel map: chMap (1-indexed .dat column) and shMap (shank)
        ripples.csv       manual annotations (ripIni/ripEnd in samples, or two columns in seconds)
        events/events_selected_manually.txt   (alternative annotation file, seconds)

Channel numbering: ``mapsCh.csv`` lists the LFP channels as 1-indexed .dat columns grouped by shank;
the reader converts them to raw 0-indexed columns. Without mapsCh.csv, the
``neurosparkmat.channels`` / ``neurosparkmat.shanks`` fields of info.mat are used.
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy.io import loadmat

from . import read_aux
from .basic_reader import LFPs_Reader, REPO_ROOT

# Where data/download_liset_data.py puts the figshare sessions
DEFAULT_DATA_PATH = os.path.join(REPO_ROOT, "data", "training_data")


class Liset_Lab_Reader(LFPs_Reader):
    """
    Reader for Liset-lab / figshare sessions.

    Liset-specific parameters (all other parameters are documented in ``LFPs_Reader``):
    - data_path (str): folder with one subfolder per session. Default ``data/training_data``.
    - channel_num (int): number of interleaved channels in the .dat. Default: from info.mat or the channel map.
    - channel_map (str): channel map file. Default ``<session>/mapsCh.csv``.
    """

    DEFAULT_DATA_PATH = DEFAULT_DATA_PATH

    def __init__(self, data_path=DEFAULT_DATA_PATH, name=None, shank=None, channels=None, channel_detection=None,
                 ttl_channel=None, downsample=False, normalize=False, numSamples=False, start=0, verbose=True,
                 invert=False, stim=False, load_data=True, scale_data=False,
                 annotation_type="manual_GT", remove_artifacts=False, sampleSize=2,
                 annotation_path=None, original_fs=30000, channel_map=None, channel_num=None):

        self.channel_num = channel_num  # needed by _read_metadata
        super().__init__(data_path=data_path if data_path is not None else DEFAULT_DATA_PATH, name=name,
                         shank=shank, channels=channels, channel_detection=channel_detection, ttl_channel=ttl_channel,
                         downsample=downsample, normalize=normalize, numSamples=numSamples, start=start,
                         verbose=verbose, invert=invert, stim=stim, load_data=load_data, scale_data=scale_data,
                         annotation_type=annotation_type, remove_artifacts=remove_artifacts, sampleSize=sampleSize,
                         annotation_path=annotation_path, original_fs=original_fs, channel_map=channel_map)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def _find_dat(self):
        """Prefer amplifier.dat, then lfp.dat, then the only/first .dat file in the session folder."""
        for preferred in ("amplifier.dat", "lfp.dat"):
            path = os.path.join(self.session_path, preferred)
            if os.path.exists(path):
                return path
        dat_files = sorted(glob.glob(os.path.join(self.session_path, "*.dat")))
        if not dat_files:
            raise FileNotFoundError(f"No .dat file found in {self.session_path}")
        if len(dat_files) > 1 and self.verbose:
            print(f"⚠️ Several .dat files in {self.session_path}, using {os.path.basename(dat_files[0])}")
        return dat_files[0]

    def _read_info_mat(self):
        """Read info.mat (or neurospark.mat) if present. Returns the loaded dict or None."""
        for fname in ("info.mat", "neurospark.mat"):
            path = os.path.join(self.session_path, fname)
            if os.path.exists(path):
                try:
                    return loadmat(path, squeeze_me=True, struct_as_record=False)
                except Exception as e:
                    print(f"⚠️ Could not read {path}: {e}")
        return None

    def _read_metadata(self):
        self.dat_file = self._find_dat()
        info = self._read_info_mat()
        neurospark = info.get("neurosparkmat") if info is not None else None

        # --- Sampling rate ---
        if info is not None and "fs" in info:
            self.original_fs = float(info["fs"])
        elif neurospark is not None and hasattr(neurospark, "sf"):
            self.original_fs = float(neurospark.sf)
        # (otherwise keep the original_fs argument)

        # --- Dead channels (1-indexed in info.mat -> raw 0-indexed) ---
        dead = np.atleast_1d(info["chDead"]) if info is not None and "chDead" in info else []
        self.dead_channels = [int(c) - 1 for c in dead if np.isfinite(c)]

        # --- Channel map: explicit file > mapsCh.csv > info.mat neurosparkmat ---
        map_file = self.channel_map or os.path.join(self.session_path, "mapsCh.csv")
        if os.path.exists(map_file):
            ch_map = read_aux.read_channel_map(map_file)
        elif neurospark is not None and hasattr(neurospark, "channels"):
            chans = np.atleast_1d(neurospark.channels).astype(int)
            shanks = np.atleast_1d(getattr(neurospark, "shanks", np.full(len(chans), np.nan))).astype(float)
            ch_map = pd.DataFrame({"channel": chans, "name": ["CH%d" % c for c in chans], "shank": shanks,
                                   "type": np.where(np.isfinite(shanks), "LFP", "AUX")})
            if self.channel_num is None:
                self.channel_num = len(chans)
        else:
            raise FileNotFoundError(f"No channel map in {self.session_path} (expected mapsCh.csv or info.mat "
                                    f"with neurosparkmat.channels); pass 'channel_map'.")

        # --- Number of interleaved channels in the .dat ---
        if self.channel_num is None:
            self.channel_num = int(ch_map["channel"].max())
        file_size = os.path.getsize(self.dat_file)
        if file_size % (self.channel_num * 2) and self.verbose:
            print(f"⚠️ .dat size is not a multiple of {self.channel_num} channels; check 'channel_num'.")

        # --- Channel table: mapped LFP channels first (map order), then the remaining columns ---
        rows, used = [], set()
        for _, r in ch_map[ch_map["type"] == "LFP"].iterrows():
            raw = int(r["channel"]) - 1
            if raw >= self.channel_num:
                raise ValueError(f"Channel map entry {r['channel']} exceeds the {self.channel_num} channels of the .dat.")
            rows.append({"raw_idx": raw, "name": r["name"], "shank": r["shank"], "type": "LFP"})
            used.add(raw)
        for raw in range(self.channel_num):
            if raw not in used:
                rows.append({"raw_idx": raw, "name": "CH%d" % (raw + 1), "shank": np.nan, "type": "AUX"})
        self.channel_table = pd.DataFrame(rows, columns=["raw_idx", "name", "shank", "type"])

        if self.verbose:
            print(f"Recording has {self.channel_num} channels at {self.original_fs} Hz "
                  f"({len(used)} mapped LFP channels)")
