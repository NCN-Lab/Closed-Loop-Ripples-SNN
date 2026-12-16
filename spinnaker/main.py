"""
SpiNNaker deployment: deploy a trained SNN on a SpiNNaker board and verify, on a recorded session, that it still
detects ripples (against the annotations, and detection by detection against the PyTorch network).

Three steps, which can run on different machines:

    prepare   read a session, encode it into UP/DOWN spikes -> spinnaker/inputs/<session>.npz
    run       run the network on SpiNNaker over an input file -> spinnaker/results/<model>_<session>.npz
              (needs pyNN + sPyNNaker and a board; torch to read the checkpoint)
    compare   score SpiNNaker against the annotations and against the PyTorch network on the same spikes

Examples
--------
    python spinnaker/main.py prepare --session 2026-07-14_14-24-41 --seconds 60
    python spinnaker/main.py run --input spinnaker/inputs/2026-07-14_14-24-41.npz
    python spinnaker/main.py compare --input spinnaker/inputs/2026-07-14_14-24-41.npz --plot 10 20

    # your own Open Ephys recording, 1-indexed detection channel, whole session
    python spinnaker/main.py prepare --reader openephys --data-path D:/recordings --session 2024-01-01_10-00-00 --channel 16
"""

import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from spinnaker.pynn_conversion import NETS_DIR
from spinnaker.spinnaker_io import INPUTS_DIR, RESULTS_DIR, load_input, load_result, result_path, save_result
from spinnaker.spinnaker_network import PAPER_MODEL, Offline_Network, spinnaker_available

DEFAULT_ZENODO_PATH = os.path.join(ROOT_DIR, "data", "Zenodo_SWR_dataset")


def cmd_prepare(args):
    from predict.SNN_Runner import SNN_Ripples
    from predict.main import READERS
    runner = SNN_Ripples(data_loader=READERS[args.reader], model_path=args.model_dir, id=args.model)
    from spinnaker.spinnaker_io import prepare_input
    prepare_input(runner, args.data_path, args.session, seconds=args.seconds, channel=args.channel,
                  start_s=args.start, out_dir=args.out)


def cmd_run(args):
    ok, msg = spinnaker_available()
    print(msg)
    if not ok:
        return 1
    inp = load_input(args.input)
    duration = inp["n_ms"] if args.seconds is None else min(inp["n_ms"], int(args.seconds * 1000))
    net = Offline_Network(inp["spike_times"], model=args.model, nets_dir=args.model_dir, gain=args.gain,
                          threshold=args.threshold, refractory_ms=args.refractory, record_hidden=args.record_hidden)
    net.run(duration)
    save_result(net, inp, out_dir=args.out)
    return 0


def cmd_compare(args):
    import matplotlib.pyplot as plt
    from spinnaker import compare as cmp

    inp = load_input(args.input)
    res_path = args.result or result_path(args.model, inp["meta"]["session"])
    pytorch_ms = cmp.pytorch_reference(inp, args.model, nets_dir=args.model_dir)
    detections = {"PyTorch": pytorch_ms}
    if os.path.exists(res_path):
        res = load_result(res_path)
        spinnaker_ms = res["out_spikes_ms"]
        cmp.score(spinnaker_ms, inp, label="SpiNNaker vs annotations")
        dead = res["meta"]["refractory_ms"]
        ag = cmp.agreement(spinnaker_ms, cmp.apply_dead_time(pytorch_ms, dead), tolerance_ms=args.tolerance)
        cmp.print_agreement(ag, tolerance_ms=args.tolerance, dead_ms=dead)
        detections = {"SpiNNaker": spinnaker_ms, "PyTorch": pytorch_ms}
    else:
        print(f"No SpiNNaker result at {res_path}: only the PyTorch reference was scored "
              f"(run `python spinnaker/main.py run --input {args.input}` on a machine with a SpiNNaker board).")
    if args.plot:
        cmp.plot_comparison(inp, detections, window=tuple(args.plot))
        plt.tight_layout()
        plt.show()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Deploy a trained ripple SNN on SpiNNaker and verify it on a recorded session.")
    sub = parser.add_subparsers(dest="command", required=True)

    def model_args(p):
        p.add_argument("--model", default=PAPER_MODEL, help=f"checkpoint name in nets/ (default: {PAPER_MODEL})")
        p.add_argument("--model-dir", default=NETS_DIR, help="folder with the checkpoints (default: nets/)")

    p = sub.add_parser("prepare", help="encode a session into a SpiNNaker input file")
    p.add_argument("--reader", choices=["liset", "openephys", "zenodo"], default="zenodo", help="data format (default: zenodo)")
    p.add_argument("--data-path", default=DEFAULT_ZENODO_PATH,
                   help="folder with one subfolder per session (default: data/Zenodo_SWR_dataset)")
    p.add_argument("--session", required=True, help="session folder name")
    p.add_argument("--channel", type=int, default=None, help="1-indexed raw channel used for detection (default: reader default)")
    p.add_argument("--seconds", type=float, default=None, help="only encode the first N seconds (default: whole session)")
    p.add_argument("--start", type=float, default=0.0, help="start of the segment (s)")
    p.add_argument("--out", default=INPUTS_DIR, help="output folder (default: spinnaker/inputs)")
    model_args(p)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="run the network on SpiNNaker over an input file")
    p.add_argument("--input", required=True, help="input file written by `prepare`")
    p.add_argument("--seconds", type=float, default=None, help="only run the first N seconds (default: whole file)")
    p.add_argument("--gain", type=float, default=1.0, help="current gain (default: 1.0)")
    p.add_argument("--threshold", type=float, default=1.0, help="firing threshold of every population (default: 1.0)")
    p.add_argument("--refractory", type=float, default=100.0, help="refractory period of the output neuron, ms (default: 100)")
    p.add_argument("--record-hidden", action="store_true", help="also record the lif1 / lif2 spikes")
    p.add_argument("--out", default=RESULTS_DIR, help="output folder (default: spinnaker/results)")
    model_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("compare", help="score SpiNNaker against the annotations and the PyTorch network")
    p.add_argument("--input", required=True, help="input file written by `prepare`")
    p.add_argument("--result", default=None, help="result file written by `run` (default: spinnaker/results/<model>_<session>.npz)")
    p.add_argument("--tolerance", type=float, default=10.0, help="SpiNNaker-PyTorch matching tolerance, ms (default: 10)")
    p.add_argument("--plot", nargs=2, type=float, metavar=("START", "END"), help="plot this window (s)")
    model_args(p)
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
