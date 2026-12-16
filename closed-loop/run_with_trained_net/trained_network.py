"""
Trained_Network: builds a SpiNNaker SNN from a trained checkpoint (nets/*.pth)
and drives it in closed loop, sending an Open Ephys TTL when the output
neuron detects a ripple. See run_trained_net.py for the entry point.
"""

import sys
import zmq
import numpy as np
from time import sleep
import threading
import os
import pyNN.spiNNaker as sim
from open_ephys.control import NetworkControl

# Repository root, for the checkpoint -> pyNN conversion shared with the SpiNNaker deployment (spinnaker/)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
from spinnaker.pynn_conversion import (checkpoint_path, load_checkpoint, tau_from_decay, lif_parameters,
                                       weight_lists, make_stdp_mechanism, make_projections)

from utils.utils_processing import *

from Test_App_OE import TestApp
from network_outside_class import NetworkRunner
from run_with_trained_net.event_listener_ttls import TTL_EventListener

class Trained_Network(NetworkRunner):
    """
    NetworkRunner subclass that loads a trained snnTorch checkpoint
    (nets/<prefix>.pth), rebuilds it as a SpiNNaker network, and works 
    in closed loop with a live Open Ephys stream. On a ripple detection
    (output neuron spike), it sends an Open Ephys TTL through the 
    NetworkControl Python interface and the Network Events Plugin 
    """

    def __init__(self, num_samples, sampling_rate, prefix=None,verbose=False,use_app=False,closed_loop=True,save_all=False,adapt_threshold=False,keep_rest=False,record=False,channel=0,gain=1.0,processor=None,threshold=1.0,auto_stop=False,parent=None,scaling_factor=1.,tolerance_ms=10,stop_time_s=None,stdp=False,app=None,ttl_duration=100,ttl_line=5,
                 network_control_ip="127.0.0.1",network_control_port=59093,event_listener_ip="127.0.0.1",event_listener_port=12313,
                 oe_gui_ip="127.0.0.1",zmq_ip="tcp://localhost",zmq_port=5556):
        """
        Parameters
        ----------
        num_samples, sampling_rate, verbose, use_app, closed_loop, save_all,
        adapt_threshold, keep_rest, record, channel, processor, auto_stop,
        parent, scaling_factor, tolerance_ms, stop_time_s, app,
        oe_gui_ip, zmq_ip, zmq_port
            Passed through to NetworkRunner.__init__ (see that class).
        prefix : str
            Filename stem of the trained checkpoint to load, i.e. the
            network built from `nets/<prefix>.pth`.
        gain : float
            Current gain applied to the membrane capacitance of each LIF
            population when converting checkpoint parameters (see
            `make_lif_population`).
        threshold : float
            Firing threshold (v_thresh) used for every LIF population.
            Results indicated thresholds around 0.8-0.9 worked well for the trained networks, but this can be adjusted
        stdp : bool
            If True, the lif2 -> lif_out connection uses an STDP
            (spike-timing-dependent plasticity) rule instead of static
            weights, so it keeps learning during the closed-loop run.
            Not recommended at present.
        ttl_duration : float
            Time (ms) after a detection TTL before it is reset to baseline
            (see `ttl_wrapper`).
        ttl_line : int
            Open Ephys TTL output line used to signal a ripple detection.
        network_control_ip : str
            IP address of the Open Ephys machine running the Network Events
            plugin (NetworkControl), used to send the detection TTLs.
        network_control_port : int
            Port of the Network Events plugin (NetworkControl).
        event_listener_ip : str
            IP address of the Open Ephys Event Broadcaster plugin.
        event_listener_port : int
            Port used by the TTL_EventListener to receive ground-truth /
            baseline TTLs from Open Ephys (Event Broadcaster plugin).
        """
        self.prefix=prefix
        self.gain=gain
        self.threshold=threshold
        self.stdp=stdp
        self.ttl_duration=ttl_duration/1000.0 # convert to seconds
        self.ttl_line=ttl_line
        self.network_control_ip=network_control_ip
        self.network_control_port=network_control_port
        self.event_listener_ip=event_listener_ip
        self.event_listener_port=event_listener_port

        super().__init__(num_samples=num_samples, sampling_rate=sampling_rate, use_app=use_app,verbose=verbose,closed_loop=closed_loop,save_all=save_all,adapt_threshold=adapt_threshold,keep_rest=keep_rest,record=record,channel=channel,processor=processor,auto_stop=auto_stop,parent=parent,scaling_factor=scaling_factor,tolerance_ms=tolerance_ms,stop_time_s=stop_time_s,app=app,
                         oe_gui_ip=oe_gui_ip,zmq_ip=zmq_ip,zmq_port=zmq_port)

    def load_class_specific(self):
        """
        Set up the Open Ephys TTL output (NetworkControl) and the
        TTL_EventListener that watches for ground-truth/baseline TTLs on a
        background thread. Called by NetworkRunner.__init__ before the
        SpiNNaker network is built.
        """
        self.network_control = NetworkControl(ip_address=self.network_control_ip, port=self.network_control_port)
        self._ttl_lock = threading.Lock() # serializes TTL sends (see send_ttl)
        self._state_lock = threading.Lock() # guards ttl_state (see receive_spikes)
        self.event_listener = TTL_EventListener(ip_address=self.event_listener_ip, port=self.event_listener_port, verbose=self.verbose)
        self.thread_events= threading.Thread(target=self.event_listener.start,daemon=True)

    def load_trainednet(self,prefix,verbose):
        """
        Load a trained snnTorch checkpoint from `nets/<prefix>.pth`
        (relative to the repo root) into `self.checkpoint`, a state-dict
        used by `make_lif_population`/`make_connection` to translate the
        trained weights and time constants into SpiNNaker network
        parameters.
        """
        path=checkpoint_path(prefix)
        self.checkpoint = load_checkpoint(path)
        if verbose:
            print(f"Loaded trained network from {path}")

    def on_stream_start(self):
        """
        Called by NetworkRunner.start_stream once Open Ephys is acquiring:
        starts the TTL event-listener thread (once) and makes sure the
        detection TTL line starts low.
        """
        if self.thread_events.ident is None: # a Thread can only be started once (start_stream also fires on resume)
            self.thread_events.start()
        self.send_ttl(line=self.ttl_line, state=0)

    def on_stop(self):
        """Leave the detection and baseline TTL lines low and stop the TTL listener when the run ends."""
        self.send_ttl(line=self.ttl_line, state=0)
        self.send_ttl(line=1, state=0)
        self.event_listener.stop()

    def make_input_connections(self,weights,verbose=False):
        """
        Implementation for making input connections
        Creates a list of excitatory and inhibitory connections based on the weights from the pretrained list.
        This occurs based on creating the neurons for each timestep of a buffer with different delays (delay-line strategy).
        weights: numpy array of shape (LIF_1, 2) where each row contains [weight_up, weight_down]
        verbose: if True, prints the weights being used for connections

        """
        if verbose:
            print("Making input connections with weights:", weights)
        

        exc_list=[]
        inh_list=[]
        for j in range(weights.shape[0]):
            weight_up,weight_down=weights[j,:]
            # Weight must be positive and is then assigned as inhibityory because of the receptor type
            # (neuron input, neuron target, weight, delay)
            for i in range(self.num_samples): # Iterate over time steps of the buffer
                if weight_up>0:
                    exc_list.append((i, j, weight_up, i+1))
                elif weight_up<0:
                    inh_list.append((i, j, -weight_up, i+1))
                    
                if weight_down>0:
                    exc_list.append((i+self.num_samples, j, weight_down, i+1))
                elif weight_down<0:
                    inh_list.append((i+self.num_samples, j, -weight_down, i+1))
        # Make connections:
        self.input_exc=sim.Projection(self.fc_in, self.lif1, sim.FromListConnector(exc_list), sim.StaticSynapse(),receptor_type="excitatory") 
        self.input_inh=sim.Projection(self.fc_in, self.lif1, sim.FromListConnector(inh_list), sim.StaticSynapse(),receptor_type="inhibitory") 


    def make_lif_population(self,label,verbose=False):
        """
        Build a SpiNNaker `IF_curr_exp` population equivalent to the
        snnTorch `Synaptic` (2nd-order LIF) population named `label` in the
        trained checkpoint, by converting its learned `alpha`/`beta` decay
        factors into membrane/synaptic time constants (tau_m, tau_syn) and
        an equivalent capacitance (scaled by `self.gain`).

        For `label == "lif_out"`, an extra neuron is added to receive the
        ground-truth/baseline TTL input, with its own (fixed) time
        constants and refractory period.

        Parameters
        ----------
        label : str
            Name of the population in the checkpoint (e.g. "lif1", "lif2",
            "lif_out").
        verbose : bool
            Unused here, kept for a consistent method signature.

        Returns
        -------
        pyNN.spiNNaker.Population
        """
        #Load alpha and beta from checkpoint
        alpha=self.checkpoint[f"{label}.alpha"].numpy()
        beta=self.checkpoint[f"{label}.beta"].numpy()
        
        # Convert alpha and beta to tau_m and tau_syn
        tau_m,tau_syn=tau_from_decay(alpha,beta)
 
        n_neurons=len(alpha) if label!="lif_out" else 2
        
        print(f"Population {label}:",n_neurons, "neurons")

        # Create the LIF population with the parameters
       
        tau_refrac=0
        if label=="lif_out": # If lif_out, set refractory period (detection refractory period) 
            # Add parameters for TTL receiver
            tau_m=[tau_m,1]
            tau_syn=[tau_syn,1]
            tau_refrac=[100,20] 
        
        tau_m= np.array(tau_m, dtype=float)

        parameters = lif_parameters(tau_m, tau_syn, tau_refrac, gain=self.gain, threshold=self.threshold)
        population=sim.Population(n_neurons, sim.IF_curr_exp(**parameters), label=label)

        return population

    def _make_stdp_connections(self,weights):
        """
        Build a pyNN STDP mechanism (pair-based spike-timing-dependent
        plasticity, symmetric tau/A for potentiation and depression) for
        the excitatory connections of `weights`, with `w_max` set from the
        largest excitatory weight found in the checkpoint. Used by
        `make_connection` when `stdp=True`.

        Returns
        -------
        pyNN.spiNNaker.STDPMechanism
        """
        return make_stdp_mechanism(sim, weights, tau=10.0, A=0.5)


    def make_connection(self,source,target,label, stdp=False,verbose=False):
        """
        Build the SpiNNaker excitatory/inhibitory projections between two
        populations from the trained checkpoint's weight matrix for
        `label` (e.g. "fc3", "fc_out"): positive weights become excitatory
        connections, negative weights become inhibitory connections (with
        the sign flipped, since pyNN expects positive inhibitory weights).
        See spinnaker/pynn_conversion.py (shared with spinnaker/, the deployment on recorded sessions).

        Parameters
        ----------
        source, target : pyNN.spiNNaker.Population
            Pre- and post-synaptic populations to connect.
        label : str
            Name of the weight matrix in the checkpoint.
        stdp : bool
            If True, the excitatory connection uses the STDP mechanism
            from `_make_stdp_connections` instead of a static synapse.
        verbose : bool
            If True, prints the number of excitatory/inhibitory
            connections created.

        Returns
        -------
        (excitatory, inhibitory) : tuple of pyNN.spiNNaker.Projection
        """
        weights=self.checkpoint[f"{label}.weight"].numpy() # [post_synaptic, pre_synaptic]

        stdp_exc=self._make_stdp_connections(weights) if stdp else None

        # Connector lists (format: pre_synaptic, post_synaptic, weight, delay=1)
        exc_list, inh_list = weight_lists(weights, delay=1)

        if verbose:
            print(f"Created {len(exc_list)} excitatory and {len(inh_list)} inhibitory connections for {label}.")

        return make_projections(sim, source, target, exc_list, inh_list, synapse_exc=stdp_exc)
    
    
        
    def define_network(self,verbose=False):
        """
        Build the full SpiNNaker network graph from the trained checkpoint:
        loads the checkpoint, opens the live-spikes connection, creates the
        input SpikeInjector population plus the lif1/lif2/lif_out
        populations and their connections (including the ground-truth TTL
        receiver), and registers the spike-received / start-stream
        callbacks. Called by NetworkRunner.__init__().
        """
        # Setup SpiNNaker simulation
        sim.setup(timestep=1.0) # 1 ms
        sim.set_number_of_neurons_per_core(sim.IF_curr_exp, 100)
        self.load_trainednet(self.prefix,verbose=verbose)
        
        # Initialize the live spikes connection
        self.connection = sim.external_devices.SpynnakerLiveSpikesConnection(
            send_labels=["sender"],
            receive_labels=["lif_out"],
            local_port=None
        )

        # Determine number of input neurons (based on the number of samples in each buffer)
        self.samples_tolerance=self.num_samples+self.tolerance_ms 
        num_inputs= (self.samples_tolerance) * 2+1  # Assuming two inputs per sample (UP/DN) + TTL channel #TODO: Think about adjustments for multiple channels  
        
        # Initialize the SpikeInjector Population - this will be used to send spikes to the network
        self.fc_in = sim.Population(
            num_inputs,
            sim.external_devices.SpikeInjector(database_notify_port_num=self.connection.local_port),
            label="sender"
        )
        
        # Initialize the Populations (based on the labels assigned during training) - snnTorch

        # Initialize the LIF1 population
        self.lif1 = self.make_lif_population("lif1")

        # Create the connections between the input fc_in and lif1 populations
        weights=self.checkpoint["fc_in.weight"].numpy() #24x2 # [post_synaptic, pre_synaptic]
        self.make_input_connections(weights,verbose=verbose)

        # Initialize the LIF2 population
        self.lif2 = self.make_lif_population("lif2",verbose=verbose)
        # Create the connections between lif1 and lif2 populations
        self.exc1,self.inh1=self.make_connection(self.lif1,self.lif2,"fc3",verbose=verbose)

        # Initialize the LIF_out population
        self.lif_out=self.make_lif_population("lif_out",verbose=verbose)
        # Create the connections between lif2 and lif_out populations
        self.excout,self.inhout=self.make_connection(self.lif2,self.lif_out,"fc_out",verbose=verbose,stdp=self.stdp)

        # Create the TTL receiver connection
        self.ttl_receiver=self.make_receive_ttls()

        # Activate live output for the lif_out population
        sim.external_devices.activate_live_output_for(self.lif_out, database_notify_port_num=self.connection.local_port)
        
        # Callbacks when spike is received and when the simulation is ready to start/resume
        self.connection.add_receive_callback("lif_out", self.receive_spikes)
        self.connection.add_start_resume_callback("sender", self.start_stream)

    def make_receive_ttls(self):
        """
        Connect the last input neuron (the TTL channel, index
        `samples_tolerance*2`) to the extra ground-truth neuron of
        `lif_out`, so that an incoming TTL from Open Ephys (converted to a
        spike by the encoding upstream) drives that neuron directly.

        Returns
        -------
        pyNN.spiNNaker.Projection
        """
        # Receive GT TTLs
        connection_list=[((self.samples_tolerance*2),1,10,1)]
        ttl_receiver=sim.Projection(self.fc_in, self.lif_out, sim.FromListConnector(connection_list), sim.StaticSynapse(),receptor_type="excitatory") 
        return ttl_receiver

    def receive_spikes(self, label, time, neuron_ids):
        """
        SpiNNaker live-spikes callback for the `lif_out` population.
        `neuron_id == 0` is the actual detection neuron: on its first
        spike since the last reset, sends an Open Ephys TTL on
        `self.ttl_line` and schedules `ttl_wrapper` to reset it after
        `ttl_duration` seconds. `neuron_id == 1` is the ground-truth/
        baseline neuron: its first spike marks the baseline as ready and
        pulses TTL line 1 for `ttl_duration` (see `baseline_marker`).
        """
        for neuron_id in neuron_ids:
            self.spikes_received[neuron_id].append(time) # 0 for detection, 1 for baseline/GT
            if neuron_id==1 and not self.event_listener.baseline_ready:
                self.event_listener.baseline_ready=True
                # Pulse on line 1 marks "baseline ready" (used to align annotated sessions). Sent from its own
                # thread so the spike callback never waits on Open Ephys.
                threading.Thread(target=self.baseline_marker, daemon=True).start()
            if neuron_id == 0 and self.use_app:
                # Claim the TTL before sending, so simultaneous callbacks can't all send a pulse
                with self._state_lock:
                    if self.ttl_state != 0:
                        continue
                    self.ttl_state = 1
                if self.send_ttl(line=self.ttl_line, state=1):
                    threading.Timer(self.ttl_duration, self.ttl_wrapper).start()
                else:
                    self.ttl_state = 0

    def send_ttl(self, line, state):
        """
        Thread-safe NetworkControl.send_ttl: the spike callback and the reset
        timers share one ZMQ socket, which must not be used by two threads at
        once. Returns True if the TTL was sent.
        """
        try:
            with self._ttl_lock:
                self.network_control.send_ttl(line=line, state=state)
            return True
        except zmq.ZMQError as e:
            print(f"TTL send failed (line {line}, state {state}): {e}")
            return False

    def baseline_marker(self):
        """Pulse TTL line 1 for `ttl_duration` s once the baseline is ready (runs on its own thread)."""
        self.send_ttl(line=1, state=1)
        sleep(self.ttl_duration)
        self.send_ttl(line=1, state=0)

    def ttl_wrapper(self,):
        """
        Reset the detection TTL line back to 0 and clear `ttl_state`.
        Scheduled by `receive_spikes` via `threading.Timer` to fire
        `ttl_duration` seconds after a detection TTL was sent.
        """
        self.send_ttl(line=self.ttl_line, state=0)
        self.ttl_state=0

