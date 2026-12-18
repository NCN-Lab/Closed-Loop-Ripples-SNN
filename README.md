# Ripples-SNN

Code accompanying the paper  
> *"Low-latency neuromorphic closed-loop control of hippocampal ripples in vivo"*,  
> Pedro Félix, Maria-Teresa Jurado-Parras, Joel Freitas, João Ventura, Liset M. de la Prida, and Paulo Aguiar*,  
> bioRxiv, 2026 (https://doi.org/10.64898/2026.07.09.737518)  
> *contact: pauloaguiar@i3s.up.pt

on detecting hippocampal ripples in local field potential (LFP) recordings with Spiking Neural Networks (SNNs).  


The LFP is band-passed (100–250 Hz) and encoded into UP/DOWN spikes; a small SNN (2 → 24 → 16 → 1
second-order LIF neurons) fires when a ripple starts. The same network runs offline in PyTorch/snntorch and in
real time on SpiNNaker.

![Pipeline: preparing the data, training the SNN, continuous inference, SpiNNaker deployment, in-vivo closed-loop testing](docs/pipeline.png)

The pipeline and where each stage lives: **preparing the data** (`read_data/`, `train_net/create_dataset/`),
**training the SNN** (`train_net/training/`), **continuous inference** (`predict/`, `train_net/validation/`),
**SpiNNaker deployment** (`spinnaker/`) and **in-vivo closed-loop testing** (`closed-loop/`).

With this repository you can

* **run the trained networks** on the published recordings (Zenodo) or on your own data,
* **retrain** them with the same pipeline, on the public Liset-lab recordings (figshare),
* **deploy** a trained network **on SpiNNaker** neuromorphic hardware and verify that it
maintains its ripple detection abilities (hardware needed),
* **run** the deployed network **in closed-loop** with Open Ephys, in vivo (hardware needed).

It is a research codebase, not an installable package: clone it and run the notebooks / scripts directly.

```
data/          datasets (git-ignored) + the Zenodo and figshare download scripts
read_data/     readers for the three data formats, annotations, spike encoding   -> 01_read_data.ipynb
train_net/
  create_dataset/   spike-encode, window and split the training data              -> 02_build_dataset.ipynb
  training/         train the SNN                                                 -> 03_train_snn.ipynb
  validation/       evaluate the networks on the Zenodo data                      -> 05_evaluate.ipynb
    test_energy/    energy benchmark of the inference (codecarbon)
predict/       run a trained SNN over a recording (offline, no hardware)          -> 04_snn_inference.ipynb
spinnaker/     deploy a trained SNN on SpiNNaker and verify it on a recording     -> 06_spinnaker_deployment.ipynb
nets/          pretrained networks (best_net_2_SEED1 = network used in vivo in the paper)
closed-loop/   real-time deployment on SpiNNaker + Open Ephys (scripts)
```

## Installation

```bash
git clone https://github.com/pedrofurrix/Closed-Loop-Ripples-SNN.git && cd Closed-Loop-Ripples-SNN
pip install -r requirements.txt
```

Tested with Python 3.12, torch 2.10, snntorch 0.9.4, numpy 1.26 and scikit-learn 1.8 (any recent versions
should work). Everything runs on the CPU: the network is small and is simulated one millisecond at a time. 
`codecarbon` is only needed for the energy benchmark, and the closed-loop packages only for `closed-loop/` (see below).

## Data

Both datasets go into `data/` by default, but a custom path may also be set to work with different data (git-ignored):

| dataset | used for | where | how |
|---|---|---|---|
| **Zenodo SWR dataset** — 2 sessions (1 PV-Cre mouse, 10 min each, without and with light stimulation, 32-channel probe, 30 kHz) recorded during the closed-loop experiments: raw Open Ephys data, manual ripple annotations and the online SNN detections | reading, inference, validation (notebooks 01, 04, 05) | `data/Zenodo_SWR_dataset/` | `python data/download_zenodo_data.py` ([doi:10.5281/zenodo.25284226](https://doi.org/10.5281/zenodo.25284226), CC BY 4.0, ~2.1 GB zip, ~2.7 GB unpacked) |
| **Liset-lab cnn-ripple data** — 4 sessions of the [figshare cnn-ripple-data](https://figshare.com/projects/cnn-ripple-data/117897) project (CC BY 4.0, ~2.5 GB) | training (notebooks 02, 03) | `data/training_data/` | `python data/download_liset_data.py` |

Expected layouts:

```
data/Zenodo_SWR_dataset/                     data/training_data/
  sessions.csv                                 <session>/
  signal_chain_cl_experiments.xml                <recording>.dat   int16, interleaved channels
  <session>/                                     info.mat          sampling rate, dead channels
    structure.oebin, continuous.dat              mapsCh.csv        channel -> shank map
    channel_map.csv                              ripples.csv       manual annotations
    events/events_selected_manually.txt
    events/events_SNN.txt
```

## Quickstart

1. Install the requirements and download the Zenodo dataset into `data/Zenodo_SWR_dataset/` with
   `python data/download_zenodo_data.py`.
2. Start Jupyter from the repository root (`jupyter lab`) and run **`read_data/01_read_data.ipynb`**.

If it runs to the end — it loads a session, plots it with the annotated ripples and the online detections, and
runs the paper network on it — everything is set up. From the command line, the equivalent check is

```bash
python predict/main.py --session 2026-07-14_14-24-41 --seconds 120
```

## Walkthrough

The notebooks are meant to be run in order; each one imports its logic from the modules next to it, so the
notebooks and the scripts always do the same thing. They are committed with their outputs so you can read them
on GitHub before running anything.

| # | notebook | data | what it does | writes |
|---|---|---|---|---|
| 01 | [`read_data/01_read_data.ipynb`](read_data/01_read_data.ipynb) | Zenodo | readers, channel selection, plot of LFP + annotations + online / offline detections | — |
| 02 | [`train_net/create_dataset/02_build_dataset.ipynb`](train_net/create_dataset/02_build_dataset.ipynb) | figshare | spike encoding → ripple-band power → labelled 180 ms windows → balanced train / test split | `train_net/datasets/dataset_2_peak.npz` |
| 03 | [`train_net/training/03_train_snn.ipynb`](train_net/training/03_train_snn.ipynb) | dataset from 02 | defines the initialisation, optimizer and loss, trains with early stopping, evaluates on the test windows | `train_net/training/runs/<run>/best_net_<run>_SEED<seed>.pth` |
| 04 | [`predict/04_snn_inference.ipynb`](predict/04_snn_inference.ipynb) | Zenodo | runs a network over a recording, scores it against the annotations and the online detections, plots and saves the predictions | `predict/predictions/` |
| 05 | [`train_net/validation/05_evaluate.ipynb`](train_net/validation/05_evaluate.ipynb) | Zenodo | windowed metrics of every network in `nets/` + continuous evaluation of the paper network | `train_net/validation/figures/` |
| 06 | [`spinnaker/06_spinnaker_deployment.ipynb`](spinnaker/06_spinnaker_deployment.ipynb) | Zenodo | deploys the paper network on SpiNNaker, plays a recorded session through the board and checks that it still detects the annotated ripples, detection by detection against the PyTorch network (board needed, otherwise skipped) | `spinnaker/inputs/`, `spinnaker/results/` |

Notebook 03 trains for a few epochs by default (`DEMO = True`, ~1 min per epoch on a laptop CPU); set
`DEMO = False` for the paper schedule (up to 400 epochs with early stopping). The dataset built here fixes a class-balancing bug of the
original pipeline and is seeded, so retraining gives networks comparable to, not identical with, those in `nets/`.

## Scripts

| command | does |
|---|---|
| `python data/download_zenodo_data.py [--list] [--dest DIR] [--keep-zip]` | download and unpack the Zenodo SWR dataset |
| `python data/download_liset_data.py [--list] [--sessions Dlx1 ...]` | download the figshare training sessions |
| `python predict/main.py --session <s> [--reader zenodo\|liset\|openephys] [--channel N] [--seconds T] [--model best_net_2_SEED1] [--out DIR] [--plot START END]` | run a network on one session and print TP / FP / FN, precision, recall, latency |
| `python train_net/create_dataset/make_spikified_data.py`, `calc_ripple_power_top.py`, `make_windows.py` | the dataset steps of notebook 02 on `data/training_data` |
| `python train_net/validation/test_energy/eval_energy.py [--reader zenodo --data-path data/Zenodo_SWR_dataset --session <s>]` | energy / emissions of the inference on one session (needs `codecarbon`) |
| `python spinnaker/main.py prepare --session <s> [--reader ...] [--channel N] [--seconds T]` | encode a session into the SpiNNaker input format (`spinnaker/inputs/<s>.npz`) |
| `python spinnaker/main.py run --input <file> [--model ...] [--threshold 1.0] [--gain 1.0] [--refractory 100] [--record-hidden]` | deploy the network on SpiNNaker and run it over an input file (board needed) → `spinnaker/results/` |
| `python spinnaker/main.py compare --input <file> [--result <file>] [--plot START END]` | verify the deployed network: ripple detection vs the annotations, agreement with PyTorch on the same spikes |

## Reading data (`read_data/`)

All readers derive from `LFPs_Reader` (`basic_reader.py`) and share the same arguments and outputs:

| reader | file | data format |
|---|---|---|
| `Zenodo_Reader` | `zenodo_reader.py` | the Zenodo SWR dataset (Open Ephys files, `sessions.csv`, `events/`) |
| `Liset_Lab_Reader` | `liset_lab_reader.py` | figshare / Liset-lab sessions: `.dat` + `mapsCh.csv` + `info.mat` + `ripples.csv` |
| `OpenEphys_Reader` | `basic_OE_reader.py` | raw Open Ephys binary recordings (`structure.oebin`); TTLs → `snn_predicts`; ripples annotated automatically when there is no manual file |

```python
from read_data.zenodo_reader import Zenodo_Reader
rec = Zenodo_Reader("data/Zenodo_SWR_dataset", "2026-07-14_14-24-41", shank=3, numSamples=60 * 30000)
rec.data            # (samples, channels), rec.fs Hz
rec.ripples_GT      # (n, 2) annotated ripples, [start, end] samples relative to `start`
rec.snn_predicts    # (n, 2) online SNN detections (TTL pulses)
```

Channel selection — all indices are 0-indexed raw `.dat` columns:

- `shank=k` loads the 8 LFP channels of shank `k` in probe (channel-map) order;
- `channels=[...]` loads exactly those columns (not together with `shank`);
- neither loads every LFP channel;
- `channel_detection` is the column used for automatic annotation, artifact removal and spike encoding
  (default: the first loaded channel; for Zenodo, the `Channel` of `sessions.csv`);
- the TTL channel is read separately into `rec.ttl_data`.

## Pretrained networks (`nets/`)

`nets/best_net_<k>_SEED<s>.pth` are the networks trained for the paper (same architecture, different training
runs / seeds). **`best_net_2_SEED1`** is the network used in the paper and deployed on SpiNNaker; it is the default
everywhere. Load one with

```python
import torch
from predict.net import Net
net = Net()
net.load_state_dict(torch.load("nets/best_net_2_SEED1.pth"))
```

## SpiNNaker deployment (`spinnaker/`)

The networks are trained in snnTorch, but in the paper they run on **SpiNNaker**, a neuromorphic platform. This
part is the step between the two: it deploys a trained network on a SpiNNaker board and verifies, on the recorded
sessions, that the network **still detects ripples once it runs on the hardware**, before it is used in closed
loop in vivo (`closed-loop/`). A recorded session is played through the board, the hardware detections are scored
against the annotated ripples, and the PyTorch network is run on exactly the same input spikes to show how
faithfully the deployment reproduces it, detection by detection.

**Deploying the network.** The trained network is translated into SpiNNaker neuron populations and synaptic
projections (`spinnaker/pynn_conversion.py`, the same translation the closed-loop scripts use): each snnTorch
`Synaptic` population becomes an `IF_curr_exp` population with τ<sub>m</sub> = −1/ln β and τ<sub>syn</sub> = −1/ln α
(1 ms timestep), positive weights excitatory and negative weights inhibitory projections. Two things differ from
the PyTorch network: every projection adds a 1 ms delay, so hardware detections come ~3 ms later, and the output
neuron has a refractory period (`--refractory`, 100 ms by default, as in the closed loop), so it fires once per
ripple. `--threshold` (1.0) and `--gain` (1.0) default to the trained values.

**Steps.** They can run on different machines, e.g. preparing the data on a laptop and running only the second
step on the computer connected to the board:

1. **prepare** (needs the data and torch): read the session with any reader, band-pass and encode the detection
   channel into UP/DOWN spikes with the same encoder as `predict/`, and save them in the format of a pyNN
   `SpikeSourceArray` — `[UP spike times, DOWN spike times]` in ms — to `spinnaker/inputs/<session>.npz`, together
   with the annotations, the online detections and a decimated LFP for plotting;
2. **run** (needs pyNN + sPyNNaker, a board and torch to read the checkpoint): deploy the network from
   `nets/<model>.pth` (`spinnaker_network.py`) and play the whole input through it in one go; the output spikes
   are saved to `spinnaker/results/<model>_<session>.npz`;
3. **compare** (verify the deployment): does the network on SpiNNaker detect the annotated ripples (TP / FP / FN,
   precision, recall, latency, same rules as `predict/`)? Does it reproduce the PyTorch network (detections paired
   one-to-one within ±10 ms, after applying the output refractory period to the PyTorch detections)? How does it
   compare with the online closed-loop detections recorded in the experiment?

Install sPyNNaker and configure the board in `~/.spynnaker.cfg` as described below for the closed loop. Without
sPyNNaker or a board, `run` exits with a message and notebook 06 skips its SpiNNaker sections; the committed
notebook was run that way.

Alternatively, this can also be tested remotely by accessing a SpiNNaker board remotely through EBRAINS. For that, follow the instructions in this link ([https://wiki.ebrains.eu/bin/view/Collabs/neuromorphic/SpiNNaker/](https://wiki.ebrains.eu/bin/view/Collabs/neuromorphic/SpiNNaker/)).

## Closed loop on SpiNNaker (`closed-loop/`)

Runs a trained network in real time: Open Ephys streams the LFP over ZMQ, the signal is encoded into UP/DOWN
spikes on the fly, the SNN runs on a SpiNNaker board, and a detection triggers either an Open Ephys TTL or an
Arduino pulse (e.g. to drive an optogenetic light source).

Requirements: a SpiNNaker board with `pyNN` + `sPyNNaker` (tested with 7.3.0; not a pip install, see
[spinnakermanchester.github.io](https://spinnakermanchester.github.io/)), the Open Ephys GUI with the ZMQ
Interface plugin (the signal chain used in the paper is `signal_chain_cl_experiments.xml` in the Zenodo dataset),
and `pyzmq`, `pyserial`, `open-ephys-python-tools`. The checkpoint → SpiNNaker conversion comes from
`spinnaker/pynn_conversion.py` (shared with the SpiNNaker deployment), so run the scripts from a full clone of the repository.

| script | output on detection |
|---|---|
| `closed-loop/run_trained_net.py` | TTL event through Open Ephys (`run_with_trained_net/`) |
| `closed-loop/run_arduino.py` | pulse from an Arduino running `run_with_arduino/arduino_out_event.ino` |

Edit the `# EDIT ME` values in the script (detection channel, serial port) and, if needed, the network `prefix`
and run options. Open Ephys addresses and ports are parameters too (the "Open Ephys connection" block); the
defaults assume the GUI runs on the same machine.

**You don't start acquisition yourself.** Open the Open Ephys GUI with the closed-loop signal chain loaded, but
don't press play. The scripts control the GUI through its HTTP server (`OpenEphysHTTPServer` from
`open-ephys-python-tools`; the server is on by default in the GUI). As soon as the SpiNNaker network is ready,
Open Ephys starts **acquiring**, or **recording** if `record=True`, into the folder set in its Record Node. At
the end of the run (after `stop_time_s` with `auto_stop=True`, or when you press Enter) the GUI is set back to
idle. `Test_App_OE.py` is the ZMQ client that receives and encodes the signal.

## Citation

If you use this code, please cite:

```bibtex
@article{felix2026ripplesnn,
  title   = {Low-latency neuromorphic closed-loop control of hippocampal ripples in vivo},
  author  = {F{\'e}lix, Pedro and Jurado-Parras, Maria-Teresa and Freitas, Joel and Ventura, Jo{\~a}o and de la Prida, Liset M. and Aguiar, Paulo},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.07.09.737518},
  url     = {https://doi.org/10.64898/2026.07.09.737518}
}
```

## License

MIT — see [LICENSE](LICENSE).


## Contact
For questions and/or bugs, please contact Paulo Aguiar pauloaguiar@i3s.up.pt

