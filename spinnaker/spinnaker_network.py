"""
Offline_Network: runs a trained SNN (nets/<model>.pth) on SpiNNaker over a pre-encoded recording.

The UP/DOWN spikes of a whole recording are known in advance, so they are loaded into a 2-neuron
``SpikeSourceArray`` (neuron 0 = UP, neuron 1 = DOWN, spike times in ms) and the network is run in one go;
the output spikes are read back at the end. This is the offline counterpart of the closed-loop runners in
closed-loop/, which stream the spikes in real time through a ``SpikeInjector`` with delay lines; the
checkpoint -> pyNN conversion is shared (spinnaker/pynn_conversion.py).

    input (2) --fc_in--> lif1 (24) --fc3--> lif2 (16) --fc_out--> lif_out (1)

Every projection has a 1 ms delay, so a detection comes out ~3 ms later than in the PyTorch network.
The output neuron has a refractory period (``refractory_ms``, 100 ms by default as in the closed loop),
so it fires at most once per ripple.

Requires pyNN + sPyNNaker and a SpiNNaker board configured in ~/.spynnaker.cfg; ``spinnaker_available()``
checks the software side before anything is built.
"""

import os
import sys

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from spinnaker.pynn_conversion import (NETS_DIR, checkpoint_path, load_checkpoint, tau_from_decay, lif_parameters,
                                       weight_lists, make_projections)

PAPER_MODEL = "best_net_2_SEED1"  # same default as predict/ (network used in the paper)
SPYNNAKER_CFG = os.path.join(os.path.expanduser("~"), ".spynnaker.cfg")


def spinnaker_available():
    """
    Check that pyNN.spiNNaker can be imported and that a sPyNNaker configuration exists.

    Returns
    -------
    (ok, message) : (bool, str). Whether a board is actually reachable is only known when the network runs.
    """
    try:
        import pyNN.spiNNaker  # noqa: F401
    except Exception as e:  # ImportError, or a broken install
        return False, (f"pyNN.spiNNaker cannot be imported ({type(e).__name__}: {e}). Install sPyNNaker "
                       "(https://spinnakermanchester.github.io/) to run the network on SpiNNaker.")
    if not os.path.exists(SPYNNAKER_CFG):
        return False, (f"pyNN.spiNNaker is installed but there is no {SPYNNAKER_CFG}: set the board "
                       "(machineName / spalloc_server) there, see the sPyNNaker documentation.")
    return True, f"pyNN.spiNNaker found; board taken from {SPYNNAKER_CFG}."


class Offline_Network:
    """
    Build the SpiNNaker network of a trained checkpoint and run it over pre-computed UP/DOWN spike times.

    Parameters
    ----------
    spike_times : [up_ms, down_ms], two lists of spike times in ms (integer timesteps), as written by
        ``spinnaker_io.prepare_input``.
    model : checkpoint name in ``nets_dir`` (without .pth).
    gain : current gain, divides the capacitance of every population (1.0 = same as PyTorch).
    threshold : firing threshold of every population (1.0 = the trained threshold).
    refractory_ms : refractory period of the output neuron (ms); hidden neurons have none.
    record_hidden : also record the spikes of lif1 and lif2.
    neurons_per_core : neurons per SpiNNaker core for the LIF populations.
    """

    def __init__(self, spike_times, model=PAPER_MODEL, nets_dir=NETS_DIR, gain=1.0, threshold=1.0,
                 refractory_ms=100.0, record_hidden=False, neurons_per_core=100, verbose=True):
        if len(spike_times) != 2:
            raise ValueError("spike_times must be [up_ms, down_ms]")
        self.spike_times = [[int(t) for t in times] for times in spike_times]
        self.model = model
        self.checkpoint = load_checkpoint(checkpoint_path(model, nets_dir))
        self.gain = gain
        self.threshold = threshold
        self.refractory_ms = refractory_ms
        self.record_hidden = record_hidden
        self.neurons_per_core = neurons_per_core
        self.verbose = verbose
        self.sim = None

    # ------------------------------------------------------------------ network
    def make_lif_population(self, label):
        """``IF_curr_exp`` population equivalent to the snnTorch population ``label`` of the checkpoint."""
        alpha = np.atleast_1d(self.checkpoint[f"{label}.alpha"].numpy()).astype(float)
        beta = np.atleast_1d(self.checkpoint[f"{label}.beta"].numpy()).astype(float)
        tau_m, tau_syn = tau_from_decay(alpha, beta)
        tau_refrac = self.refractory_ms if label == "lif_out" else 0
        parameters = lif_parameters(tau_m, tau_syn, tau_refrac, gain=self.gain, threshold=self.threshold)
        if self.verbose:
            print(f"Population {label}: {len(alpha)} neurons")
        return self.sim.Population(len(alpha), self.sim.IF_curr_exp(**parameters), label=label)

    def make_connection(self, source, target, label):
        """Excitatory + inhibitory projections from the checkpoint's weight matrix ``label`` (1 ms delay)."""
        weights = self.checkpoint[f"{label}.weight"].numpy()  # [post, pre]
        exc_list, inh_list = weight_lists(weights, delay=1)
        if self.verbose:
            print(f"{label}: {len(exc_list)} excitatory and {len(inh_list)} inhibitory connections")
        return make_projections(self.sim, source, target, exc_list, inh_list)

    def define_network(self):
        """Set up the simulation and build input -> lif1 -> lif2 -> lif_out."""
        import pyNN.spiNNaker as sim
        self.sim = sim
        sim.setup(timestep=1.0)  # 1 ms, as in training
        sim.set_number_of_neurons_per_core(sim.IF_curr_exp, self.neurons_per_core)

        # Input: neuron 0 = UP spikes, neuron 1 = DOWN spikes
        self.fc_in = sim.Population(2, sim.SpikeSourceArray(spike_times=self.spike_times), label="input")
        self.lif1 = self.make_lif_population("lif1")
        self.input_exc, self.input_inh = self.make_connection(self.fc_in, self.lif1, "fc_in")
        self.lif2 = self.make_lif_population("lif2")
        self.exc1, self.inh1 = self.make_connection(self.lif1, self.lif2, "fc3")
        self.lif_out = self.make_lif_population("lif_out")
        self.excout, self.inhout = self.make_connection(self.lif2, self.lif_out, "fc_out")

        self.lif_out.record(["spikes"])
        if self.record_hidden:
            self.lif1.record(["spikes"])
            self.lif2.record(["spikes"])

    # ---------------------------------------------------------------------- run
    @staticmethod
    def _spike_times(population):
        """Recorded spike times (ms) of a population: one array per neuron."""
        trains = population.get_data(["spikes"]).segments[0].spiketrains
        return [np.asarray(train.magnitude, dtype=float) for train in trains]

    def run(self, duration_ms):
        """
        Build the network, run it for ``duration_ms`` and return the output spike times (ms).

        After the run, ``self.out_spikes_ms`` holds the detections and, with ``record_hidden``,
        ``self.hidden_spikes_ms = {"lif1": [...], "lif2": [...]}`` the hidden spikes per neuron.
        """
        self.duration_ms = int(duration_ms)
        self.define_network()
        try:
            self.sim.run(self.duration_ms)
            self.out_spikes_ms = self._spike_times(self.lif_out)[0]
            self.hidden_spikes_ms = ({"lif1": self._spike_times(self.lif1), "lif2": self._spike_times(self.lif2)}
                                     if self.record_hidden else None)
        finally:
            self.sim.end()
        if self.verbose:
            print(f"SpiNNaker run of {duration_ms} ms finished: {len(self.out_spikes_ms)} output spikes")
        return self.out_spikes_ms
