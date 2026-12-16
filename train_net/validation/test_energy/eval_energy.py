"""
Energy benchmark of SNN ripple inference on one recording session.

The script:
  1. loads one LFP channel of a session with one of the ``read_data`` readers,
  2. band-passes it (100-250 Hz) and encodes it into UP/DOWN spikes at 1 ms resolution,
  3. runs a trained SNN over the whole spike train while ``codecarbon`` measures the energy used,
  4. prints the energy / emissions and how many output spikes the network produced.

By default it runs on a figshare training session (download it first with
``python data/download_liset_data.py --sessions Thy7``) using a checkpoint from ``nets/``.

Examples
--------
    python train_net/validation/test_energy/eval_energy.py
    python train_net/validation/test_energy/eval_energy.py --device gpu --seconds 120
    python train_net/validation/test_energy/eval_energy.py --reader zenodo \\
        --data-path /path/to/Zenodo_SWR_dataset --session 2026-07-14_14-24-41
"""

import argparse
import os
import sys

import numpy as np
import torch
from codecarbon import EmissionsTracker

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from predict.net import Net
from read_data.read_aux import bandpass_filter
from read_data.liset_lab_reader import Liset_Lab_Reader
from read_data.basic_OE_reader import OpenEphys_Reader
from read_data.zenodo_reader import Zenodo_Reader

from process_signal import spikify_signal

READERS = {"liset": Liset_Lab_Reader, "openephys": OpenEphys_Reader, "zenodo": Zenodo_Reader}
DEFAULT_MODEL = os.path.join(ROOT_DIR, "nets", "best_net_1_SEED20.pth")


def load_spikes(reader, data_path, session, channel=None, seconds=None, adapt=20):
    """
    Load one channel of a session and encode it into UP/DOWN spikes.

    Parameters
    ----------
    reader : str, key of READERS.
    data_path, session : str, passed to the reader.
    channel : int, optional
        1-indexed raw .dat channel. Default: the reader's detection channel
        (sessions.csv for Zenodo, the first channel otherwise).
    seconds : float, optional, only use the first ``seconds`` of the recording.
    adapt : float, adaptive-threshold window (s); 0 uses one fixed threshold for the whole signal.

    Returns
    -------
    spikes : (n_ms, 2) array, recording : the reader instance.
    """
    kwargs = dict(normalize=True, verbose=False,
                  numSamples=False if seconds is None else int(seconds * 30000))
    if channel is not None:
        kwargs.update(channels=[channel - 1], channel_detection=channel - 1)
    recording = READERS[reader](data_path, session, **kwargs)

    signal = recording.data[:, recording.detection_idx].astype(np.float64)
    filtered = bandpass_filter(signal, bandpass=[100, 250], fs=recording.fs, order=4)

    duration = len(filtered) / recording.fs
    spikes, _ = spikify_signal(
        filtered, fs=recording.fs,
        time_max=adapt if adapt else duration,  # threshold window (s)
        overlap=0.5, adapt_threshold=bool(adapt),
        window_size=0.1, sample_ratio=0.25, scaling_factor=1.0, refractory=0.0003,
        factor=int(recording.fs / 1000),         # 1 ms per spike-train sample
    )
    return spikes, recording


def run_energy_test(spikes, model_path=DEFAULT_MODEL, cpu=True, project_name="snn_energy"):
    """
    Run the SNN over the spike train while codecarbon tracks the energy.

    Returns
    -------
    dict with the energy (kWh), emissions (kg CO2eq), run time (s) and number of output spikes.
    """
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")

    net = Net().to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    net.reset_state()

    input_tensor = torch.tensor(spikes, dtype=torch.float32, device=device).unsqueeze(0)  # (1, time, 2)

    tracker = EmissionsTracker(project_name=project_name, log_level="error", save_to_file=False)
    tracker.start()
    with torch.no_grad():
        spk_out = net(input_tensor)
    emissions = tracker.stop()

    data = tracker.final_emissions_data
    return {
        "energy_kWh": data.energy_consumed,
        "emissions_kgCO2eq": emissions,
        "duration_s": data.duration,
        "n_output_spikes": int(spk_out.sum().item()),
    }


argument_parser = argparse.ArgumentParser(description="Energy consumption of SNN inference on one recording session")
argument_parser.add_argument("--reader", choices=sorted(READERS), default="liset", help="data format (default: liset)")
argument_parser.add_argument("--data-path", default=Liset_Lab_Reader.DEFAULT_DATA_PATH,
                             help="folder with one subfolder per session (default: data/training_data)")
argument_parser.add_argument("--session", default="Thy7_2020-11-11_16-05-00", help="session folder name")
argument_parser.add_argument("--channel", type=int, default=None, help="1-indexed raw channel (default: reader default)")
argument_parser.add_argument("--seconds", type=float, default=None, help="only use the first N seconds")
argument_parser.add_argument("--adapt", type=float, default=20, help="adaptive threshold window in s (0 = fixed)")
argument_parser.add_argument("--model", default=DEFAULT_MODEL, help="trained network (.pth)")
argument_parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")


if __name__ == "__main__":
    args = argument_parser.parse_args()

    print(f"Session {args.session} ({args.reader}) from {args.data_path}")
    spikes, recording = load_spikes(args.reader, args.data_path, args.session,
                                    channel=args.channel, seconds=args.seconds, adapt=args.adapt)
    print(f"Raw channel {recording.channel_detection + 1}, {recording.duration:.1f} s of data "
          f"-> {spikes.shape[0]} spike-train steps, {int(spikes.sum())} input spikes")

    results = run_energy_test(spikes, model_path=args.model, cpu=args.device == "cpu",
                              project_name=f"snn_energy_{args.session}_{args.device}")

    print(f"\nInference time:   {results['duration_s']:.2f} s")
    print(f"Energy consumed:  {results['energy_kWh'] * 3.6e6:.2f} J ({results['energy_kWh']:.3e} kWh)")
    print(f"Emissions:        {results['emissions_kgCO2eq']:.3e} kg CO2eq")
    print(f"Output spikes:    {results['n_output_spikes']}")
