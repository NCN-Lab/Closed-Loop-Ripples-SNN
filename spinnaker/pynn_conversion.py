"""
Conversion of a trained snnTorch checkpoint (nets/<model>.pth) into SpiNNaker (pyNN) network parameters.

Shared by the SpiNNaker deployment on recorded sessions (spinnaker/spinnaker_network.py) and the closed-loop runners
(closed-loop/run_with_trained_net/trained_network.py, and through it closed-loop/run_with_arduino/). Only the
parts that are identical in both live here; what differs stays in each runner:

* offline: 2 input neurons (UP, DOWN) fed by a SpikeSourceArray, 1 output neuron;
* closed loop: a SpikeInjector with one input neuron per buffer sample and delay lines, and a second output
  neuron that receives the Open Ephys ground-truth / baseline TTL.

The snnTorch ``Synaptic`` neuron (2nd-order LIF) maps to pyNN's ``IF_curr_exp``:

    beta  = exp(-1 / tau_m)        -> tau_m   = -1 / log(beta)
    alpha = exp(-1 / tau_syn)      -> tau_syn = -1 / log(alpha)

with time in ms (1 ms timestep), and a capacitance ``cm`` that makes one unit of weight move the membrane as
in snnTorch (``gain`` scales the input current). Positive weights become excitatory projections, negative weights
inhibitory projections with the sign flipped (pyNN expects positive inhibitory weights).

numpy is the only import at module level: pyNN is passed in as ``sim`` and torch is imported when a checkpoint
is loaded, so the module can be imported (and the network checked) on a machine without either.
"""

import os

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NETS_DIR = os.path.join(ROOT_DIR, "nets")


def checkpoint_path(model, nets_dir=NETS_DIR):
    """Path of the checkpoint ``<nets_dir>/<model>.pth``."""
    return os.path.join(nets_dir, model + ".pth")


def load_checkpoint(path):
    """Load a checkpoint (state dict of ``predict.net.Net``) on the CPU."""
    import torch
    return torch.load(path, map_location=torch.device("cpu"))


def tau_from_decay(alpha, beta):
    """snnTorch decay factors -> (tau_m, tau_syn) in timesteps (ms)."""
    tau_m = -1 / np.log(beta)
    tau_syn = -1 / np.log(alpha)
    return tau_m, tau_syn


def lif_parameters(tau_m, tau_syn, tau_refrac, gain=1.0, threshold=1.0):
    """
    ``IF_curr_exp`` parameters equivalent to an snnTorch ``Synaptic`` population.

    tau_m, tau_syn : arrays (one value per neuron), in ms
    tau_refrac : refractory period (ms), scalar or one value per neuron
    gain : current gain, divides the capacitance
    threshold : firing threshold (v_thresh); resting and reset potentials are 0
    """
    return {
        'cm': tau_m / (1 / (1 - np.exp(-1 / tau_m))) / gain,
        'i_offset': 0.0,
        'tau_m': tau_m,
        'tau_refrac': tau_refrac,
        'tau_syn_E': tau_syn,
        'tau_syn_I': tau_syn,
        'v_reset': 0,
        'v_rest': 0,
        'v_thresh': threshold,
    }


def weight_lists(weights, delay=1):
    """
    Split a weight matrix ``[post, pre]`` into pyNN ``FromListConnector`` lists.

    Returns
    -------
    exc_list, inh_list : lists of ``[pre, post, weight, delay]`` (inhibitory weights made positive)
    """
    # Positive weights (excitatory) / negative weights (inhibitory); np.where gives (post, pre) indices
    post_idx_exc, pre_idx_exc = np.where(weights > 0)
    post_idx_inh, pre_idx_inh = np.where(weights < 0)

    weights_exc = weights[post_idx_exc, pre_idx_exc]
    weights_inh = -weights[post_idx_inh, pre_idx_inh]  # pyNN expects positive inhibitory weights

    exc_list = np.column_stack((pre_idx_exc, post_idx_exc, weights_exc, np.full_like(weights_exc, delay))).tolist()
    inh_list = np.column_stack((pre_idx_inh, post_idx_inh, weights_inh, np.full_like(weights_inh, delay))).tolist()
    return exc_list, inh_list


def make_stdp_mechanism(sim, weights, tau=10.0, A=0.5):
    """
    Pair-based STDP for the excitatory connections of ``weights`` (``[post, pre]``), with ``w_max`` the largest
    excitatory weight. Only used by the closed-loop runners (``stdp=True``, not recommended).
    """
    weights_exc = weights[weights > 0]
    w_max_exc = np.max(weights_exc) if len(weights_exc) > 0 else 1.0
    timing_rule = sim.SpikePairRule(tau_plus=tau, tau_minus=tau, A_plus=A, A_minus=A)
    weight_rule = sim.AdditiveWeightDependence(w_max=w_max_exc, w_min=0.0)
    return sim.STDPMechanism(timing_dependence=timing_rule, weight_dependence=weight_rule, weight=None, delay=None)


def make_projections(sim, source, target, exc_list, inh_list, synapse_exc=None):
    """
    Excitatory and inhibitory ``Projection`` from ``source`` to ``target``. ``synapse_exc`` replaces the static
    excitatory synapse (e.g. an STDP mechanism).

    Returns
    -------
    (excitatory, inhibitory) : tuple of pyNN Projections
    """
    if synapse_exc is None:
        excitatory = sim.Projection(source, target, sim.FromListConnector(exc_list), sim.StaticSynapse(), receptor_type="excitatory")
    else:
        excitatory = sim.Projection(source, target, sim.FromListConnector(exc_list), synapse_exc, receptor_type="excitatory")
    inhibitory = sim.Projection(source, target, sim.FromListConnector(inh_list), sim.StaticSynapse(), receptor_type="inhibitory")
    return excitatory, inhibitory
