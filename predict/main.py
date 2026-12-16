"""
Run a trained SNN on one recording session and report its ripple detections.

The LFP of the detection channel is band-passed (100-250 Hz), encoded into UP/DOWN spikes and fed to the
network; detections are compared with the session's ground-truth ripples (TP / FP / FN, latency).

Examples
--------
    # Zenodo SWR dataset (default), paper network
    python predict/main.py --session 2026-07-14_14-24-41 --seconds 120

    # figshare / Liset-lab session, another checkpoint, save the predictions
    python predict/main.py --reader liset --data-path data/training_data \\
        --session Dlx1_2021-02-12_12-46-54 --model best_net_1_SEED20 --out predict/predictions

    # your own Open Ephys recording (1-indexed raw channel used for detection)
    python predict/main.py --reader openephys --data-path D:/recordings --session 2024-01-01_10-00-00 --channel 16
"""

import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from predict.SNN_Runner import SNN_Ripples, NETS_DIR, PAPER_MODEL
from read_data.liset_lab_reader import Liset_Lab_Reader
from read_data.basic_OE_reader import OpenEphys_Reader
from read_data.zenodo_reader import Zenodo_Reader

READERS = {"zenodo": Zenodo_Reader, "liset": Liset_Lab_Reader, "openephys": OpenEphys_Reader}
DEFAULT_ZENODO_PATH = os.path.join(ROOT_DIR, "data", "Zenodo_SWR_dataset")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a trained ripple SNN on one session.")
    parser.add_argument("--reader", choices=sorted(READERS), default="zenodo", help="data format (default: zenodo)")
    parser.add_argument("--data-path", default=DEFAULT_ZENODO_PATH,
                        help="folder with one subfolder per session (default: data/Zenodo_SWR_dataset)")
    parser.add_argument("--session", required=True, help="session folder name")
    parser.add_argument("--channel", type=int, default=None,
                        help="1-indexed raw channel used for detection (default: reader default)")
    parser.add_argument("--seconds", type=float, default=None, help="only use the first N seconds")
    parser.add_argument("--model", default=PAPER_MODEL, help=f"checkpoint name in nets/ (default: {PAPER_MODEL})")
    parser.add_argument("--model-dir", default=NETS_DIR, help="folder with the checkpoints (default: nets/)")
    parser.add_argument("--out", default=None, help="save predictions and metrics to this folder")
    parser.add_argument("--plot", nargs=2, type=float, metavar=("START", "END"), help="plot this window (s)")
    args = parser.parse_args(argv)

    runner = SNN_Ripples(data_loader=READERS[args.reader], model_path=args.model_dir, id=args.model)
    data_kwargs = {}
    if args.channel is not None:
        data_kwargs.update(channels=[args.channel - 1], channel_detection=args.channel - 1)
    if args.seconds is not None:
        data_kwargs["numSamples"] = int(args.seconds * 30000)
    runner.prepare_data(data_path=args.data_path, name=args.session, verbose=False, **data_kwargs)
    runner.run_prediction(verbose=False)

    if args.out:
        runner.save_spikes_predictions(output_dir=args.out)
    if args.plot:
        runner.plot_window(window=tuple(args.plot))


if __name__ == "__main__":
    sys.exit(main())
