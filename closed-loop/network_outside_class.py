"""
NetworkRunner: base class for the closed-loop SNN runner. Handles the
Open Ephys GUI connection, ZMQ streaming lifecycle (start/stop), and the
live-spike callback plumbing shared by both the SpiNNaker Arduino-output
runner (run_with_arduino/) and the TTL-output runner (run_with_trained_net/).
"""

import numpy as np
from time import sleep
from utils.utils_processing import *

import pyNN.spiNNaker as sim
from Test_App_OE import TestApp
from datetime import datetime
import os

from open_ephys.control import OpenEphysHTTPServer,NetworkControl

class NetworkRunner:
    """
    Base class for the closed-loop SNN runner.

    Owns the Open Ephys GUI connection, the SpiNNaker live-spikes streaming
    lifecycle, and the ZMQ TestApp used to feed encoded spikes into the
    network. Subclasses (Trained_Network, Arduino_Network) plug in the
    actual network definition and what happens when the output neuron
    detects a ripple (send a TTL, trigger an Arduino pulse, etc.) by
    overriding the placeholder methods below (`define_network`,
    `make_lif_population`, `make_connection`, `load_class_specific`,
    `receive_spikes`, `ttl_wrapper`) and the `on_stream_start` / `on_stop`
    hooks. Starting/stopping Open Ephys, the TestApp and SpiNNaker is shared
    (`start_stream`, `stop_network`).
    """

    def __init__(self, num_samples=20,sampling_rate=30000,use_app=True, verbose=False,closed_loop=False,
                 save_all=False,adapt_threshold=False,processor=None,keep_rest=False,
                 record=False,channel=0,auto_stop=False,parent=None,scaling_factor=1.0,tolerance_ms=10,stop_time_s=None,app=None,
                 oe_gui_ip="127.0.0.1",zmq_ip="tcp://localhost",zmq_port=5556):
        """
        Initializes the NetworkRunner class. 
        num_samples: Number of samples in the buffer (int,ms)
        sampling_rate: Sampling rate in Hz (int)
        use_app: Whether to use the TestApp for ZMQ connection (bool)
        verbose: Whether to print verbose output (bool)
        closed_loop: Whether to run in closed-loop mode (bool)
        save_all: Whether to save all data (bool)
        adapt_threshold: Whether to adapt the threshold (bool)
        processor: The processor object for handling events (object)
        keep_rest: Whether to keep the extra samples in the buffer for the next iteration (bool)
        record: Whether to record data in Open Ephys (bool)
        channel: The channel number for the TestApp (int, 0-indexed)
        auto_stop: Whether to automatically stop after a certain time defined by a pre-recorded session (bool)
        parent: the parent directory for pre-recorded sessions (str)
        scaling_factor: Scaling factor for the threshold for UP/DN encoding (float)
        tolerance_ms: Tolerance in milliseconds for the UP/DN encoding (int)
        stop_time_s: Defines the duration in seconds to automatically stop the network (float)
        app: The TestApp class to use for ZMQ connection (class)
        oe_gui_ip: IP address of the machine running the Open Ephys GUI, whose HTTP server is used to
            start/stop acquisition and recording from Python (str)
        zmq_ip: ZMQ endpoint (without port) of the Open Ephys ZMQ Interface plugin (str)
        zmq_port: Data port of the ZMQ Interface plugin; the heartbeat socket uses zmq_port+1 (int)
        """
        self.num_samples = num_samples
        self.spikes_received = [[], []]
        self.connection = None
        self.use_app=use_app
        self.closed_loop=closed_loop
        self.sampling_rate=sampling_rate
        self.verbose = verbose
        self.save_all=save_all
        self.processor=processor
        self.record=record
        self.channel=channel
        self.auto_stop=auto_stop
        self.parent=parent
        self.acquisition_started = False
        self.keep_rest=keep_rest
        self.adapt_threshold=adapt_threshold
        self.scaling_factor=scaling_factor
        self.tolerance_ms=tolerance_ms
        self.oe_gui_ip=oe_gui_ip
        self.zmq_ip=zmq_ip
        self.zmq_port=zmq_port
        # Open Ephys GUI HTTP server -> lets this script control the GUI (acquire / record / idle) from Python.
        # NOTE: start_stream() makes Open Ephys start acquiring (or recording, if record=True) by itself.
        self.oe_gui = OpenEphysHTTPServer(address=self.oe_gui_ip)
        print(f"Open Ephys GUI HTTP server initialized at {self.oe_gui_ip}.")
        self.ttl_state=0 if self.closed_loop else 1 # TTL state for the closed-loop control (0: detection, 1: baseline/rest)
        self._shutting_down = False

        self.stop_time_s=stop_time_s

        self.load_class_specific()

        self.define_network(verbose=self.verbose)
        if self.use_app:
            app_class = app if app is not None else TestApp
            self.app=app_class(connection=self.connection,sampling_rate=sampling_rate,num_samples=num_samples,verbose=self.verbose,save_all=self.save_all,
                               adapt_threshold=adapt_threshold,processor=self.processor,ip=self.zmq_ip,port=self.zmq_port,keep_rest=keep_rest,
                               channel=self.channel,scaling_factor=scaling_factor,tolerance_ms=self.tolerance_ms)
        else:
            self.app=None
            print("No TestApp instance created, using default connection.")

        if self.auto_stop:
            if self.stop_time_s is not None:
                self.duration = self.stop_time_s
                print(f"Auto-stop enabled with specified stop time: {self.stop_time_s} seconds.")
            elif self.parent is not None:
                self.calculate_duration()
            else:
                raise ValueError("auto_stop=True needs either stop_time_s or parent (a pre-recorded session folder).")

    def calculate_duration(self):
        """
        Compute the recording duration (in seconds) for a pre-recorded
        session, used by `auto_stop` to know when to stop the network.

        Reads `timestamps.npy` from the Open Ephys recording folder under
        `self.parent` (tries the standard "Record Node .../continuous"
        layout first, then falls back to a flatter "continuous" layout) and
        sets `self.duration` to the timestamp span. No-op if `self.parent`
        is None.
        """
        if self.parent is not None:
            list_dir=os.listdir(self.parent)
            try:
                file=list_dir[0]
                record_file=os.path.join(self.parent,file,"experiment1","recording1","continuous")
                list_2=os.listdir(record_file)
                folder=os.path.join(record_file,list_2[0])
                timestamps_file= os.path.join(folder,"timestamps.npy")
                self.timestamps = np.load(timestamps_file)
                self.duration=self.timestamps[-1]-self.timestamps[0]
                print("Recording duration (s):", self.duration)
            except Exception as e:
                try:
                    file=os.path.join(self.parent,"continuous")
                    list_2=os.listdir(file)
                    timestamps_file=  os.path.join(file,list_2[0],"timestamps.npy")
                    self.timestamps = np.load(timestamps_file)
                    self.duration=self.timestamps[-1]-self.timestamps[0]
                    print("Recording duration (s):", self.duration)

                except Exception as e:
                    print("Error loading timestamps for duration calculation:", e)
                    raise e
                

    def _shutdown(self):
        """
        Tear everything down: stop the SpiNNaker simulation, the ZMQ TestApp,
        run the subclass `on_stop` hook (e.g. reset TTL line, close serial
        port) and set the Open Ephys GUI back to IDLE (stops acquisition/recording).
        """
        self._shutting_down = True

        # End SpiNNaker simulation
        sim.external_devices.request_stop()
        sim.end()

        # Stop listening ZMQ application
        if self.app is not None:
            self.app.stop()
            print("Stopped App.")
        else:
            print("TestApp not initialized.")

        self.on_stop()

        # Stop Open Ephys acquisition/recording
        print("GUI STATUS:",self.oe_gui.status())
        print("Stopping Open Ephys GUI...")
        self.oe_gui.idle()
        print("Stopped Open Ephys GUI.")

    def stop_error(self):
        """
        Emergency shutdown path used when the network cannot continue
        (e.g. no processor set). Tears everything down and raises a
        RuntimeError to abort the run.
        """
        self._shutdown()
        raise RuntimeError("No processor set. Cannot continue without a processor.")

    def receive_spikes(self, label, time, neuron_ids):
        """
        SpiNNaker live-spikes callback, fired whenever the output
        population spikes. `neuron_ids` are the indices of the neurons
        that fired at time `time` (ms). Placeholder: subclasses override
        this to react to a detection (e.g. send a TTL, trigger Arduino).
        """
        pass

    def start_acquisition(self):
        """
        Start Open Ephys through its HTTP server: RECORD if `self.record`
        (going through IDLE first so a new recording is created), otherwise
        ACQUIRE (unless it is already acquiring/recording).
        """
        status=self.oe_gui.status()
        if self.record:
            if status !="IDLE":
                self.oe_gui.idle()
                sleep(0.2)
            self.oe_gui.record()
            print("Begin Recording!")
        elif status not in ("ACQUIRE", "RECORD"):
            self.oe_gui.acquire()
            print("Begin Acquiring!")
        self.acquisition_started = True
        print("GUI Status:",self.oe_gui.status())

    def start_stream(self, label, connection):
        """
        SpiNNaker "start/resume" callback, fired once the live connection
        is ready to accept input spikes: starts Open Ephys acquisition/
        recording, runs the subclass `on_stream_start` hook, and starts
        the ZMQ TestApp that streams encoded LFP spikes into the network.
        """
        if self._shutting_down:
            print("Network is shutting down, not starting stream.")
            return

        self.start_acquisition()
        self.on_stream_start()

        if self.use_app:
            print(f"Starting App for ZMQ connection with OE for label: {label}")
            if self.verbose:
                print(f"ZMQ endpoint {self.zmq_ip}:{self.zmq_port}, sampling rate {self.sampling_rate} Hz")
            self.app.start() # blocks until the app is stopped
        else:
            sleep(1)
            if self.processor is None:
                print("WARNING: No processor set. Cannot continue without a processor.")
                self.stop_error()
            else:
                print(f"Starting stream for {label} on port {connection.local_port}")

    def stop_network(self,verbose=False):
        """
        Stop the run: wait for the auto-stop duration (`stop_time_s`, or the
        length of the pre-recorded session in `parent`) once acquisition has
        started, or block on an Enter keypress if `auto_stop` is False. Then
        tear everything down (see `_shutdown`).
        """
        if self.auto_stop:
            print("Auto-stop enabled. Waiting for acquisition to start...")
            while not self.acquisition_started:
                sleep(0.1)
            print(f"Acquisition started. Waiting {self.duration}s to stop.")
            sleep(max(self.duration-1.1, 0))
        else:
            input("Press Enter to stop ...")
        print("Stopping...")
        self._shutdown()

    def on_stream_start(self):
        """Hook run in `start_stream` after Open Ephys starts, before the TestApp starts. Override in subclasses."""
        pass

    def on_stop(self):
        """Hook run in `_shutdown` before Open Ephys is set to IDLE. Override in subclasses."""
        pass


    # Placeholder methods for subclasses to implement
    def define_network(self,verbose=False):
        """
        Build the SpiNNaker network graph (populations + connections) from
        a trained checkpoint. Placeholder: implemented by subclasses.
        """
        pass

    def make_lif_population(self,num_neurons,label):
        """
        Create a SpiNNaker LIF neuron population with parameters converted
        from a trained checkpoint. Placeholder: implemented by subclasses.
        """
        pass

    def make_connection(self,source,target,label,verbose=False):
        """
        Create the SpiNNaker projection(s) between two populations from a
        trained checkpoint's weight matrix. Placeholder: implemented by
        subclasses.
        """
        pass

    def run_network(self):
        """Block and run the SpiNNaker simulation until externally stopped."""
        sim.external_devices.run_forever()

    def load_class_specific(self):
        """
        Hook for subclass-specific setup that must run before
        `define_network` (e.g. connecting to the Arduino, setting up the
        Open Ephys TTL controller/event listener). Placeholder: implemented
        by subclasses.
        """
        pass


    def ttl_wrapper(self,):
        """
        Callback scheduled via `threading.Timer` to reset the TTL/output
        state a fixed delay after a detection. Placeholder: implemented by
        subclasses.
        """
        pass
