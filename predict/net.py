"""
The SNN architecture used everywhere in this repository: training (train_net/training),
windowed / continuous evaluation (train_net/validation) and inference (predict/SNN_Runner.py).

    input (UP, DOWN) -> fc_in -> LIF1 -> fc3 -> LIF2 -> fc_out -> LIF_out (1 neuron)

All neurons are snntorch ``Synaptic`` (2nd-order LIF) neurons with learnable current (alpha) and
membrane (beta) decays, a fixed threshold and reset-to-zero. Linear layers have no bias.

Two ways of running it (see ``Net.forward``):
  - training / windowed evaluation: ``net(x, reset=True, extra_steps=5)`` — every window starts from a
    clean state, and 5 zero-input steps let the neurons react to events at the end of the window;
  - streaming inference: ``net(x)`` — the state is kept between calls, so a long recording can be fed
    in chunks (call ``net.reset_state()`` before a new recording).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn


def _lif_step(cur, syn, mem, alpha, beta, thr):
    """
    One step of an snntorch ``Synaptic`` neuron with reset_mechanism="zero", reset_delay=False, written with
    plain tensor operations (same order of operations, so the result is bit-identical).
    """
    reset = (mem - thr > 0).float()     # neurons that spiked at the previous step
    syn = alpha * syn + cur
    mem = beta * mem + syn
    syn = syn - syn * reset             # reset to zero
    mem = mem - mem * reset
    spk = (mem - thr > 0).float()
    mem = mem - (spk - reset) * mem     # reset right after the spike
    return spk, syn, mem


def _decay(value, size, placeholder):
    """alpha/beta for a layer of ``size`` neurons as a float32 tensor (scalar or per-neuron)."""
    if value is None:
        value = placeholder
    value = torch.as_tensor(value, dtype=torch.float32)
    if value.dim() == 0 and size is not None:
        value = torch.full((size,), float(value), dtype=torch.float32)
    return value.clone()


class Net(nn.Module):
    """
    Parameters
    ----------
    input_to_hidden, hiddenL3Dim, hidden_to_out : (in, out) sizes of fc_in, fc3 and fc_out.
    v_thr : firing threshold of every neuron.
    spike_grad : surrogate gradient used for training.
    alpha1, beta1, alpha2, beta2 : initial current / membrane decays of LIF1 and LIF2, as a scalar or a
        tensor with one value per neuron. ``None`` uses ``placeholder_val`` (fine when a trained checkpoint
        is loaded afterwards, which overwrites them). The training notebook draws them at random.
    alpha_out, beta_out : initial decays of the output neuron (stored as scalars, as in the checkpoints).
    placeholder_val : value used for decays left as ``None``.
    """

    def __init__(self, input_to_hidden=(2, 24), hiddenL3Dim=(24, 16), hidden_to_out=(16, 1), v_thr=1.0,
                 spike_grad=snn.surrogate.fast_sigmoid(), alpha1=None, beta1=None, alpha2=None, beta2=None,
                 alpha_out=None, beta_out=None, placeholder_val=0.5):
        super().__init__()
        placeholder_val = float(placeholder_val)  # decays must be floating point to become Parameters
        lif_kwargs = dict(threshold=v_thr, reset_mechanism="zero", reset_delay=False, spike_grad=spike_grad,
                          learn_alpha=True, learn_beta=True, learn_threshold=False)

        # Input (UP/DOWN spikes) -> LIF1
        self.fc_in = nn.Linear(input_to_hidden[0], input_to_hidden[1], bias=False, dtype=torch.float32)
        self.lif1 = snn.Synaptic(alpha=_decay(alpha1, input_to_hidden[1], placeholder_val),
                                 beta=_decay(beta1, input_to_hidden[1], placeholder_val), **lif_kwargs)

        # LIF1 -> LIF2
        self.fc3 = nn.Linear(hiddenL3Dim[0], hiddenL3Dim[1], bias=False, dtype=torch.float32)
        self.lif2 = snn.Synaptic(alpha=_decay(alpha2, hiddenL3Dim[1], placeholder_val),
                                 beta=_decay(beta2, hiddenL3Dim[1], placeholder_val), **lif_kwargs)

        # LIF2 -> output neuron (scalar decays, matching the trained checkpoints)
        self.fc_out = nn.Linear(hidden_to_out[0], hidden_to_out[1], bias=False, dtype=torch.float32)
        self.lif_out = snn.Synaptic(alpha=_decay(alpha_out, None, placeholder_val),
                                    beta=_decay(beta_out, None, placeholder_val), **lif_kwargs)

        self.reset_state()

    def reset_state(self):
        """Forget the neuron states (call before feeding a new recording in streaming mode)."""
        self.syn1, self.mem1, self.spk1 = None, None, None
        self.syn2, self.mem2, self.spk2 = None, None, None
        self.syn_out, self.mem_out, self.spk_out = None, None, None

    def _init_states(self):
        self.syn1, self.mem1 = self.lif1.reset_mem()
        self.syn2, self.mem2 = self.lif2.reset_mem()
        self.syn_out, self.mem_out = self.lif_out.reset_mem()

    def forward(self, x: torch.Tensor, reset: bool = False, extra_steps: int = 0, record: bool = False):
        """
        Run the network over the time dimension of ``x``.

        Parameters
        ----------
        x : tensor (batch, time, 2), or (time, 2) for a single sequence.
        reset : start from a clean state (training / windowed evaluation). Otherwise the state of the
            previous call is continued (streaming inference); it is initialised on the first call.
        extra_steps : number of zero-input steps appended after the input (5 during training).
        record : also return the spikes, membrane potentials and input currents of every layer.

        Returns
        -------
        spk_out : tensor (batch, time + extra_steps, n_out) with the output spikes, or, when ``record``,
        a tuple ``(spk, mem, cur)`` where each element is a tuple (LIF1, LIF2, LIF_out) of tensors
        shaped (batch, time + extra_steps, n_neurons).

        Without gradients (inference / evaluation) and without ``record``, a faster implementation of the
        same neuron update is used (``_forward_fast``); it gives bit-identical spikes.
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # single sequence -> batch of 1
        batch_size, duration, n_inputs = x.shape

        if not record and not torch.is_grad_enabled():
            return self._forward_fast(x, reset=reset, extra_steps=extra_steps)

        if reset or self.mem1 is None:
            self._init_states()

        spk_rec, mem_rec, cur_rec = ([], [], []), ([], [], []), ([], [], [])
        zero_input = None
        for t in range(duration + extra_steps):
            if t < duration:
                input_t = x[:, t, :]
            else:
                if zero_input is None:
                    zero_input = torch.zeros((batch_size, n_inputs), dtype=torch.float32, device=x.device)
                input_t = zero_input

            # Input -> LIF1
            cur1 = self.fc_in(input_t)
            self.spk1, self.syn1, self.mem1 = self.lif1(cur1, self.syn1, self.mem1)
            # LIF1 -> LIF2
            cur2 = self.fc3(self.spk1)
            self.spk2, self.syn2, self.mem2 = self.lif2(cur2, self.syn2, self.mem2)
            # LIF2 -> output neuron
            cur_out = self.fc_out(self.spk2)
            self.spk_out, self.syn_out, self.mem_out = self.lif_out(cur_out, self.syn_out, self.mem_out)

            spk_rec[2].append(self.spk_out)
            if record:
                for i, (s, m, c) in enumerate(((self.spk1, self.mem1, cur1), (self.spk2, self.mem2, cur2))):
                    spk_rec[i].append(s), mem_rec[i].append(m), cur_rec[i].append(c)
                mem_rec[2].append(self.mem_out), cur_rec[2].append(cur_out)

        if not record:
            return torch.stack(spk_rec[2], dim=1)  # (batch, time, n_out)
        stack = lambda recs: tuple(torch.stack(r, dim=1) for r in recs)
        return stack(spk_rec), stack(mem_rec), stack(cur_rec)

    @torch.no_grad()
    def _forward_fast(self, x, reset=False, extra_steps=0):
        """Inference-only forward pass (no autograd, no snntorch module overhead); see ``forward``."""
        batch_size, duration, n_inputs = x.shape
        if extra_steps:
            x = torch.cat([x, torch.zeros((batch_size, extra_steps, n_inputs), dtype=x.dtype, device=x.device)], dim=1)

        layers = [(self.lif1, self.fc_in.weight), (self.lif2, self.fc3.weight), (self.lif_out, self.fc_out.weight)]
        params = [(lif.alpha.clamp(0, 1), lif.beta.clamp(0, 1), lif.threshold) for lif, _ in layers]

        # Continue from the stored state (streaming) unless reset; a missing state starts at zero
        states = []
        for (lif, weight), (syn, mem) in zip(layers, ((self.syn1, self.mem1), (self.syn2, self.mem2),
                                                       (self.syn_out, self.mem_out))):
            shape = (batch_size, weight.shape[0])
            if reset or mem is None or mem.shape != shape:
                syn = torch.zeros(shape, dtype=torch.float32, device=x.device)
                mem = torch.zeros(shape, dtype=torch.float32, device=x.device)
            states.append([syn, mem])

        w3_in, w_out = self.fc3.weight, self.fc_out.weight
        cur_in = F.linear(x, self.fc_in.weight)  # input currents of every step at once
        out = torch.empty((batch_size, x.shape[1], w_out.shape[0]), dtype=torch.float32, device=x.device)
        (a1, b1, t1), (a2, b2, t2), (a3, b3, t3) = params
        (s1, m1), (s2, m2), (s3, m3) = states
        for t in range(x.shape[1]):
            k1, s1, m1 = _lif_step(cur_in[:, t], s1, m1, a1, b1, t1)
            k2, s2, m2 = _lif_step(F.linear(k1, w3_in), s2, m2, a2, b2, t2)
            k3, s3, m3 = _lif_step(F.linear(k2, w_out), s3, m3, a3, b3, t3)
            out[:, t] = k3

        self.syn1, self.mem1, self.spk1 = s1, m1, k1
        self.syn2, self.mem2, self.spk2 = s2, m2, k2
        self.syn_out, self.mem_out, self.spk_out = s3, m3, k3
        return out

