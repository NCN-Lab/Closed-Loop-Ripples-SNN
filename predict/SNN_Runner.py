
from collections import deque
import sys

import torch
import torch.nn as nn
import snntorch as snn
import os
import numpy as np
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

try:  # imported as predict.SNN_Runner
    from .net import Net
except ImportError:  # run / imported from the predict folder
    from net import Net
from read_data.liset_lab_reader import Liset_Lab_Reader
from read_data.basic_OE_reader import OpenEphys_Reader
from read_data.zenodo_reader import Zenodo_Reader

NETS_DIR = os.path.join(ROOT_DIR, "nets")
PAPER_MODEL = "best_net_2_SEED1"  # network used in the paper (and deployed on SpiNNaker)


class SNN_Ripples():
    def __init__(self, input_to_hidden=(2,24), hiddenL3Dim=(24,16), hidden_to_out=(16,1), v_thr=1.0, data_loader=Zenodo_Reader, model_path=NETS_DIR, id=PAPER_MODEL, verbose=False, device="cpu"):
        """
        Initialize the SNN ripple detector and load a trained model, then provide the methods to run inference.

        Parameters
        ----------
        input_to_hidden : tuple(int, int), dimensions of input layer and hidden layer 1.
        hiddenL3Dim : tuple(int, int), optional, dimensions of hidden layer 1 and hidden layer 2.
        hidden_to_out : tuple(int, int), optional, dimensions of hidden layer 2 and output layer.
        v_thr : float, optional - Initial membrane potential threshold used by the LIF neurons.
        data_loader : class or callable, optional
            Data loader used to read electrophysiological recordings and generate spike-encoded inputs.
        model_path : str, optional
            Path to the directory containing the trained model weights.
        id : str, optional
            Identifier of the model checkpoint to load (without the ``.pth`` extension).
        verbose : bool, optional
            If ``True``, prints additional information while loading the model.
        device : str, optional
            "cpu" (default) or "cuda". Inference steps through the recording one millisecond at a time with
            batch size 1, which is faster on the CPU than on a GPU.

        Notes
        -----
        The network runs on ``device`` (CPU by default). The specified model checkpoint
        is loaded and the network is set to evaluation mode.
        """

        # Device
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        print("Using device:", self.device)
        self.SNN=Net(input_to_hidden=input_to_hidden, hiddenL3Dim=hiddenL3Dim, hidden_to_out=hidden_to_out, v_thr=v_thr, spike_grad=snn.surrogate.fast_sigmoid(), placeholder_val=1).to(self.device)
        self.DataLoader=data_loader
        self.model_path=model_path
        self.id=id
        self.verbose=verbose
        self.load_model(model_path=model_path,id=id)
        

    def load_model(self, model_path=NETS_DIR, id=PAPER_MODEL):
        """
        Loads the trained model from the specified path.
        
        Args:
            model_path (str): The path to the directory containing the pre-trained SNN.
            id (str): The identifier for the model file to load.
        """
        net_path = os.path.join(model_path, f"{id}.pth")

        if self.verbose:
            print(f"Loading model from: {net_path}")
            checkpoint = torch.load(net_path, map_location=self.device)

            print(checkpoint.keys())
            for key, value in checkpoint.items():
                print(f'{key}: {value.shape if hasattr(value, "shape") else len(value)}')

        self.SNN.load_state_dict(torch.load(net_path, map_location=self.device))
        self.SNN.eval()  # Set the network to evaluation mode


    def prepare_data(
        self, 
        #---------- Data Loading ----------
        data_path=None, name=None, shank=None, downsample=False, normalize=False, numSamples=False, start=0, invert=False,
        stim=None, channels=None, scale_data=False, annotation_type="manual_GT", remove_artifacts=False,
        ttl_channel=None, channel_detection=None, sampleSize=2, annotation_path=None, original_fs=30000, verbose=True,
        reader_kwargs=None,

        # ---------- Spike encoding ----------
        time_max=20.0, overlap=0.5, adapt_threshold=True, window_size=0.10, sample_ratio=0.25, scaling_factor=1.0, 
        refractory=0.0003, factor=None, initial_value=None, bandpass=(100, 250), order=4, filter=True, spikify=True

        ):
        """
        Load an electrophysiological recording and optionally convert it into
        UP/DOWN spike trains for SNN inference.
        Parameters are explained further in the data loader class, which is expected to be passed as `data_loader` during initialization.
        ``reader_kwargs`` (dict) is forwarded to the data loader for reader-specific options
        (e.g. ``channel_map``, ``experiment``/``recording`` for OpenEphys_Reader).
        """
        


        self.recording = self.DataLoader(
            data_path=data_path,
            name=name,
            shank=shank,
            downsample=downsample,
            normalize=normalize,
            numSamples=numSamples,
            start=start,
            verbose=verbose,
            invert=invert,
            stim=stim,
            load_data=True,
            channels=channels,
            scale_data=scale_data,
            annotation_type=annotation_type,
            remove_artifacts=remove_artifacts,
            ttl_channel=ttl_channel,
            channel_detection=channel_detection,
            sampleSize=sampleSize,
            annotation_path=annotation_path,
            original_fs=original_fs,
            **(reader_kwargs or {}),
        )
        if spikify:
            self.spikes, self.threshold = self.recording.encode_to_spikes(
                time_max=time_max,
                overlap=overlap,
                adapt_threshold=adapt_threshold,
                window_size=window_size,
                sample_ratio=sample_ratio,
                scaling_factor=scaling_factor,
                refractory=refractory,
                factor=factor,
                initial_value=initial_value,
                verbose=verbose,
                bandpass=bandpass,
                order=order,
                filter=filter,
            )

            return self.spikes
    

    def run_prediction(self, window=None,  verbose=True):
        """
        Run the trained SNN on the encoded spike train and evaluate the
        resulting ripple detections.

        Parameters
        ----------
        window : tuple(float, float), optional
            Time window ``(start, end)`` in seconds over which to perform
            inference. If ``None``, the entire spike train is processed.
        verbose : bool, optional
            If ``True``, prints additional information during inference.

        Returns
        -------
        None

        Notes
        -----
        The selected input spike train is stored in ``self.input_spikes`` and
        passed through the trained SNN in evaluation mode. The resulting binary
        output spike train is stored in ``self.spk_train``, while the predicted
        spike times (in milliseconds) are stored in ``self.spk_out``.
        Performance metrics, including true positives, false positives, false
        negatives, and detection latencies, are computed using
        ``evaluate_performance`` and stored in ``self.results``.
        """
        self.window = window
        self.spk_freq=self.recording.fs_spikes
        if window is not None:
            window_start = int(window[0]*self.spk_freq)
            window_end = int(window[1]*self.spk_freq)  # Convert to milliseconds
            spikes = self.spikes[window_start:window_end]
        else:
            spikes=self.spikes

        self.input_spikes=spikes

        # tensors
        input_tensor = torch.tensor(spikes, dtype=torch.float32).to(self.device)

        curr_gt_idx = 0
        active_gts = deque()
        TP = FP = FN = TN = 0
        total_steps = input_tensor.shape[0]

        session_spikes = []
        lif_out_refrac_times = torch.full(size=(1,), fill_value=-10000.0, device=self.device)

        self.SNN.reset_state()

        # Run network
        with torch.no_grad():

            curr_input = input_tensor.unsqueeze(0)
            # Network
            self.spk_out=self.SNN(curr_input)
        self.spk_train=self.spk_out.squeeze().cpu().numpy()

        # Convert binary spike train to spike times
        

        self.spk_out = np.where(self.spk_train> 0)[0]* 1000 / self.spk_freq        
        print(f"✅ Finished running SNN '{self.id}' on session '{self.recording.name}'")
        self.evaluate_performance(self.spk_out, start_counting=0, tolerance=20, max_detection_offset=100, fp_grouping_window=100, extra_tolerance=100)

    def evaluate_performance(self,spikes_ms=None,start_counting=0,tolerance=20,max_detection_offset=100,fp_grouping_window=100,extra_tolerance=100):
        """
        Evaluate ripple detection performance using predicted spike times.

        True-positive detections are defined as spikes occurring within a
        detection window around the onset of a ground-truth ripple. Remaining
        detections outside all valid ripple windows are grouped into false-positive
        events.

        Parameters
        ----------
        spikes_ms : array-like, optional
            Predicted spike times in milliseconds. If ``None``, the spike times
            stored in ``self.spk_out`` are used.
        start_counting : float, optional
            Time (s) after which detections should be considered for evaluation.
            Ground-truth ripples and predicted spikes occurring before this time
            are ignored.
        tolerance : float, optional
            Time (ms) before the ripple onset during which detections are still
            considered valid.
        max_detection_offset : float, optional
            Maximum time (ms) after ripple onset during which a detection is
            counted as a true positive.
        fp_grouping_window : float, optional
            Time window (ms) used to merge consecutive false-positive spikes into
            a single false-positive event.
        extra_tolerance : float, optional
            Additional time (ms) added to the end of each detection window when
            determining whether extra spikes should be ignored rather than counted
            as false positives.

        Returns
        -------
        dict
            Dictionary containing the evaluation results with the following keys:

            - ``TP`` : Number of true-positive detections.
            - ``FP`` : Number of grouped false-positive events.
            - ``FN`` : Number of missed ripples.
            - ``latencies`` : Detection latencies (ms) relative to ripple onset.
            - ``tp_spikes`` : Spike times (ms) corresponding to true positives.
            - ``fp_spikes`` : Spike times (ms) corresponding to false positives.
            - ``detected_ripples`` : Indices of the detected ground-truth ripples.
        """

        ripples = self.recording.ripples_GT
        if ripples is None:
            ripples = np.empty((0, 2))
            print("⚠️ No ground truth annotations: every detection is counted as a false positive.")
        # Ground truth in ms (ripples_GT is in samples at recording.fs)
        ripples_ms = np.asarray(ripples, dtype=float).reshape(-1, 2) / self.recording.fs * 1000
        if spikes_ms is None:
            spikes_ms = self.spk_out
        spikes_ms = np.asarray(spikes_ms, dtype=float)

        # Restrict the ground truth to the inference window (spikes are already relative to its start)
        start_counting_ms = start_counting * 1000
        if self.window is not None:
            window_start, window_end = np.array(self.window, dtype=float) * 1000  # s -> ms
            ripples_ms = ripples_ms[(ripples_ms[:, 0] >= window_start) & (ripples_ms[:, 1] <= window_end)] - window_start
            start_counting_ms -= window_start

        if start_counting_ms > 0:
            # Remove ripples and spikes before the counting window
            ripples_ms = ripples_ms[ripples_ms[:, 0] >= start_counting_ms]
            spikes_ms = spikes_ms[spikes_ms >= start_counting_ms]

        if len(ripples_ms) == 0:
            # No ripples: all spikes are FPs
            # Group FPs
            fp_count = 0
            if len(spikes_ms) > 0:
                sorted_spikes = np.sort(spikes_ms)
                current_fp_end = -np.inf
                for spk in sorted_spikes:
                    if spk > current_fp_end:
                        fp_count += 1
                        current_fp_end = spk + fp_grouping_window # jitter 
                    else:
                        # Extend window? Or just ignore? 
                        # Usually we just count events. Let's say the event lasts fp_grouping_window.
                        pass
            self.results = {"TP": 0, "FP": fp_count, "FN": 0, "latencies": np.array([]), "tp_spikes": np.array([]),
                            "fp_spikes": np.array([]), "detected_ripples": np.array([])}
            return self.results

        # Define valid detection windows for each ripple
        # Window: [start - tolerance, start + max_detection_offset + tolerance]
        # Note: max_detection_offset is usually relative to start.
        if ripples_ms.ndim == 1:
            ripple_starts=ripples_ms
        else:
            ripple_starts = ripples_ms[:, 0]
        valid_windows = []
        for start in ripple_starts:
            w_start = start - tolerance
            w_end = start + max_detection_offset
            valid_windows.append((w_start, w_end))
        
        # Sort spikes
        spikes_ms = np.sort(spikes_ms)
        
        tp_count = 0
        fn_count = 0
        latencies = []
        tp_spikes=[]
        fp_spikes=[]
        detected_ripple_indices=[]
        # Track which spikes are used for TPs to exclude them from FP count
        used_spike_indices = set()
        
        # 1. Check for TPs and FNs
        for r_idx, (w_start, w_end) in enumerate(valid_windows):
            # Find spikes in window
            # Search sorted
            idx_start = np.searchsorted(spikes_ms, w_start, side='left') # find first spike >= w_start
            idx_end = np.searchsorted(spikes_ms, w_end, side='right') # find first spike > w_end

            in_window_indices = np.arange(idx_start, idx_end) # if not same, there are spikes in window
            
            if in_window_indices.size:                
                tp_count += 1
                # Calculate latency (first spike relative to ripple start)
                first_spike = spikes_ms[in_window_indices[0]]
                tp_spikes.append(first_spike)
                detected_ripple_indices.append(r_idx)
                latencies.append(first_spike - ripple_starts[r_idx])
                
                # Mark these spikes as part of a TP (so not FPs)
                # Note: A single spike could theoretically trigger multiple ripples if they overlap heavily,
                # but usually we just mark it used.
                for idx in in_window_indices:
                    used_spike_indices.add(idx)
            else:
                fn_count += 1
                
        # 2. Count FPs (grouping remaining spikes)
        fp_count = 0
        current_fp_end = -np.inf
        valid_windows_extended = [
            (w_start, w_end + extra_tolerance)
            for (w_start, w_end) in valid_windows
        ]
        for i, spk in enumerate(spikes_ms):
            if i in used_spike_indices:
                continue
                
            # Check if this spike falls into ANY valid ripple window (even if that ripple was already detected by another spike)
            # This prevents counting extra spikes during a detected ripple as FPs.
            # Optimization: We could merge all valid windows, but simple check is okay for now.
            is_in_valid_window = False

            # add extra tolerance to avoid edge cases
            for w_start, w_end in valid_windows_extended:
                if w_start <= spk <= w_end:
                    is_in_valid_window = True
                    break
            
            if is_in_valid_window:
                continue
                
            # It's an FP candidate
            if spk > current_fp_end:
                fp_count += 1
                fp_spikes.append(spk)
                current_fp_end = spk + fp_grouping_window

        print(f"TP: {tp_count}, FP: {fp_count}, FN: {fn_count}, Latencies: {latencies}")
        precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0
        recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        mean_latency = np.mean(latencies) if latencies else np.nan
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}, Mean Latency: {mean_latency:.2f} ms")
        results = {
            "TP": tp_count,
            "FP": fp_count,
            "FN": fn_count,
            "latencies": np.asarray(latencies),
            "tp_spikes": np.asarray(tp_spikes),
            "fp_spikes": np.asarray(fp_spikes),
            "detected_ripples": np.asarray(detected_ripple_indices),
        }
        self.results = results
        return results


    def save_spikes_predictions(self, output_dir="./predictions"):
        """
        Save the predicted spike times and evaluation results.

        Files created:
            <session_name>_predictions.npz
            <session_name>_metrics.json
        """

        os.makedirs(os.path.join(output_dir, str(self.id)), exist_ok=True)

        # Determine session name
        session_name = self.recording.name
        if session_name is None:
            session_name = "session"

        # Remove file extension if present
        session_name = os.path.splitext(os.path.basename(session_name))[0]

        # ---------- Save predictions ----------
        np.savez(
            os.path.join(output_dir,str(self.id), f"{session_name}_predictions.npz"),
            input_spikes=np.asarray(self.input_spikes),
            predicted_spikes=np.asarray(self.spk_out),
            tp=self.results["TP"],
            fp=self.results["FP"],
            fn=self.results["FN"],
            tp_spikes=np.asarray(self.results["tp_spikes"]),
            fp_spikes=np.asarray(self.results["fp_spikes"]),
            detected_ripples=np.asarray(self.results["detected_ripples"]),
            latencies=np.asarray(self.results["latencies"]),
            threshold=self.threshold,
            window=self.window,
            data_path=self.recording.data_path,
            name=self.recording.name,
            channels=self.recording.channels,
            channel_detection=self.recording.channel_detection,
            annotation_path=self.recording.annotation_path, 
        )

        # ---------- Compute summary metrics ----------
        precision = self.results["TP"] / (self.results["TP"] + self.results["FP"] + 1e-10)
        recall = self.results["TP"] / (self.results["TP"] + self.results["FN"] + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)

        metrics = {
            "session": session_name,
            "TP": int(self.results["TP"]),
            "FP": int(self.results["FP"]),
            "FN": int(self.results["FN"]),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "mean_latency_ms": float(np.mean(self.results["latencies"])) if len(self.results["latencies"]) else None,
            "median_latency_ms": float(np.median(self.results["latencies"])) if len(self.results["latencies"]) else None,
            "num_predictions": int(len(self.spk_out)),
        }

        with open(os.path.join(output_dir, str(self.id), f"{session_name}_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4)

        print(f"Saved predictions to '{output_dir}'")


    def load_spikes(self, output_dir="./predictions", session_name=None):
        """
        Load spike times from a file.

        Args:
            output_dir (str): Directory containing the prediction files.
            session_name (str): Name of the session.
        """
        if session_name is None:
            session_name = "session"

        filepath = os.path.join(output_dir, str(self.id), f"{session_name}_predictions.npz")
        results_file = np.load(filepath)
        self.results={
            "TP": results_file["tp"],
            "FP": results_file["fp"],
            "FN": results_file["fn"],
            "latencies": results_file["latencies"],
            "tp_spikes": results_file["tp_spikes"],
            "fp_spikes": results_file["fp_spikes"],
            "detected_ripples": results_file["detected_ripples"],
        }
        self.spk_out = results_file["predicted_spikes"]
        self.input_spikes = results_file["input_spikes"]
        self.window = results_file["window"]
        self.prepare_data(data_path=results_file["data_path"], name=results_file["name"], channels=results_file["channels"], channel_detection=results_file["channel_detection"], annotation_path=results_file["annotation_path"],downsample=4000)
        self.recording.filter_data(bandpass=(100, 250), order=4,)

        with open(os.path.join(output_dir, str(self.id), f"{session_name}_metrics.json"), "r") as f:
            self.metrics = json.load(f)
        print('✅ Loaded spikes and metrics from', filepath)

    def plot_window(
        self,
        window=None,
        plot_input_spikes=True,
        filename=None,
        show=True,
    ):
        """
        Plot the filtered LFP together with
            • Ground-truth ripples
            • SNN Output spikes
            • True-positive detections
            • False-positive detections
            • Optional encoder UP/DOWN spikes
        """



        # -------------------------------------------------
        # Recording
        # -------------------------------------------------
        channel = self.recording.detection_idx
        if not hasattr(self.recording, "filtered_data"):
            self.recording.filter_data(bandpass=(100, 250), order=4)
        signal = self.recording.filtered_data[:, channel]

        fs = self.recording.fs
        time = np.arange(len(signal)) / fs # Convert to seconds

        ripples = np.asarray(self.recording.ripples_GT) / fs # Convert to seconds
        spikes_out=self.spk_out/ self.spk_freq # Convert to seconds
        tp_spikes = self.results["tp_spikes"] / self.spk_freq
        fp_spikes = self.results["fp_spikes"] / self.spk_freq
        detected = set(self.results["detected_ripples"])

        # -------------------------------------------------
        # Window
        # -------------------------------------------------
        if window is None:
            w_start = 0
            w_end = time[-1]
        else:
            w_start, w_end = window

        mask = (time >= w_start) & (time <= w_end)

        time_plot = time[mask]
        signal_plot = signal[mask]

        tp_plot = tp_spikes[(tp_spikes >= w_start) & (tp_spikes <= w_end)]
        fp_plot = fp_spikes[(fp_spikes >= w_start) & (fp_spikes <= w_end)]
        spikes_out_plot= spikes_out[(spikes_out >= w_start) & (spikes_out <= w_end)]
        # -------------------------------------------------
        # Figure
        # -------------------------------------------------
        fig, ax = plt.subplots(figsize=(15,4))

        ax.plot(
            time_plot,
            signal_plot,
            color="black",
            lw=0.7,
            alpha=0.8,
        )

        ymin, ymax = signal_plot.min(), signal_plot.max()
        yrange = ymax - ymin

        y_spikes=ymin*0.8


        ax.eventplot(
        spikes_out_plot,
        lineoffsets=y_spikes,
        linelengths=0.15*yrange,
        colors="purple",
        linewidths=0.8,
        )

        # -------------------------------------------------
        # Input encoder spikes
        # -------------------------------------------------
        if plot_input_spikes:

            spike_time = np.arange(len(self.input_spikes)) / self.spk_freq

            if window is not None:
                mask = (spike_time >= w_start) & (spike_time <= w_end)
                spike_time = spike_time[mask]
                spikes = self.input_spikes[mask]
            else:
                spikes = self.input_spikes

            up = spike_time[spikes[:, 0] == 1]
            down = spike_time[spikes[:, 1] == 1]

            h = 0.12 * yrange

            ax.vlines(
                up,
                ymax - h,
                ymax,
                color="red",
                lw=0.5,
                alpha=0.35,
                label="UP",
            )

            ax.vlines(
                down,
                ymin,
                ymin + h,
                color="blue",
                lw=0.5,
                alpha=0.35,
                label="DOWN",
            )

        # -------------------------------------------------
        # Ground-truth ripples
        # -------------------------------------------------
        for idx, (start, end) in enumerate(ripples):

            if end < w_start or start > w_end:
                continue

            detected_flag = idx in detected

            ax.axvspan(
                start,
                end,
                color="gold",
                alpha=0.25,
                label="GT ripple" if idx == 0 else None,
            )

            if not detected_flag:

                ax.axvspan(
                    start,
                    end,
                    color="royalblue",
                    alpha=0.12,
                    label="Missed ripple" if idx == 0 else None,
                )

        # -------------------------------------------------
        # TP detections
        # -------------------------------------------------
        for i, t in enumerate(tp_plot):

            ax.axvline(
                t,
                color="green",
                lw=1.2,
                ls="--",
                label="TP" if i == 0 else None,
            )

        # -------------------------------------------------
        # FP detections
        # -------------------------------------------------
        fp_width = 2 / self.spk_freq      # ≈2 ms

        for i, t in enumerate(fp_plot):

            ax.axvline(
                t,
                color="red",
                lw=1.2,
                ls="--",
                label="FP" if i == 0 else None,
            )

            ax.axvspan(
                t,
                t + fp_width,
                color="red",
                alpha=0.15,
            )

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------
        TP = self.results["TP"]
        FP = self.results["FP"]
        FN = self.results["FN"]

        precision = TP / (TP + FP) if TP + FP else 0
        recall = TP / (TP + FN) if TP + FN else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

        ax.set_title(
            f"TP={TP}   FP={FP}   FN={FN}    "
            f"Precision={precision:.2f}    "
            f"Recall={recall:.2f}    "
            f"F1={f1:.2f}"
        )

        ax.set_xlim(w_start, w_end)
        ax.set_ylim(ymin, ymax)

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("100-250 Hz LFP (a.u.)")

        ax.grid(alpha=0.3)

        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), loc="upper right")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()

        if filename is not None:
            plt.savefig(filename, dpi=300)

        if show:
            plt.show()
        else:
            plt.close(fig)

        return fig, ax