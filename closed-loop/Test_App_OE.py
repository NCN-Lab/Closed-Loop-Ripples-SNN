"""
Core ZMQ client used by the closed-loop pipeline to receive raw LFP samples
from the Open Ephys ZMQ Interface plugin, buffer/filter them, and run the
UP/DOWN spike encoding in real time (see utils/utils_processing.py). TestApp
is imported by every closed-loop entry point (network_outside_class.py,
run_arduino.py, run_trained_net.py, arduino_network.py, trained_network.py).
"""

import zmq
import numpy as np
import uuid
from threading import Thread, current_thread
from utils.utils_processing import * # THIS IS THE PROCESSING MODULE THAT CONTAINS THE BUFFERING, FILTERING AND UP-DOWN DETECTION LOGIC
import time
import json
import matplotlib.pyplot as plt
import os
import cProfile

class Event(object):
    """
    Represents an event received from the Open Ephys ZMQ Interface plugin
    (e.g. a TTL edge, a parameter change, a timestamp marker). Used by
    TestApp.callback() to decode the 'event' messages it receives; the
    closed-loop pipeline only acts on TTL events (see callback()).
    """

    event_types = {0: 'TIMESTAMP', 1: 'BUFFER_SIZE', 2: 'PARAMETER_CHANGE',
                   3: 'TTL', 4: 'SPIKE', 5: 'MESSAGE', 6: 'BINARY_MSG'}

    def __init__(self, _d, _data=None):
        """
        Parameters
        ----------
        _d : dict
            Event header fields (as decoded from the plugin's JSON
            message), used to populate this instance's attributes
            (type, stream, sample_num, source_node, ...).
        _data : bytes, optional
            Raw binary payload for the event. When present, decodes
            `event_line`/`event_state`/`event_word` from it, and for a
            TIMESTAMP event, the timestamp itself.
        """
        self.type = None
        self.stream = ''
        self.sample_num = 0
        self.source_node = 0
        self.event_state = 0
        self.event_line = 0
        self.event_word = 0
        self.numBytes = 0
        self.data = b''
        self.__dict__.update(_d)
        self.timestamp = None

        # noinspection PyTypeChecker
        self.type = Event.event_types[self.type]
        if _data:
            self.data = _data
            self.numBytes = len(_data)

            dfb = np.frombuffer(self.data, dtype=np.uint8)
            self.event_line = dfb[0]

            dfb = np.frombuffer(self.data, dtype=np.uint8, offset=1)
            self.event_state = dfb[0]

            dfb = np.frombuffer(self.data, dtype=np.uint64, offset=2)
            self.event_word = dfb[0]

        if self.type == 'TIMESTAMP':
            t = np.frombuffer(self.data, dtype=np.int64)
            self.timestamp = t[0]

    def set_data(self, _data):
        """ Sets event data """
        self.data = _data
        self.numBytes = len(_data)

    def __str__(self):
        """Prints info about the event"""
        ds = self.__dict__.copy()
        del ds['data']
        return str(ds)


class Spike(object):
    """
    Represents a sorted-spike event received from the Open Ephys ZMQ
    Interface plugin. Used by TestApp.callback() to decode 'spike'
    messages; currently only printed for inspection, not otherwise acted
    on by the closed-loop pipeline.
    """

    def __init__(self, _d, _data=None):
        """
        Parameters
        ----------
        _d : dict
            Spike header fields (electrode, sample_num, num_channels,
            num_samples, sorted_id, threshold, ...), used to populate this
            instance's attributes.
        _data : bytes, optional
            Raw waveform payload for the spike.
        """
        self.stream = ''
        self.source_node = 0
        self.electrode = 0
        self.sample_num = 0
        self.num_channels = 0
        self.num_samples = 0
        self.sorted_id = 0
        self.threshold = []

        self.__dict__.update(_d)
        self.data = _data

    def __str__(self):
        """Prints info about the event"""
        ds = self.__dict__.copy()
        del ds['data']
        return str(ds)


class TestApp(object):
    """
    ZMQ client for the Open Ephys ZMQ Interface plugin. Connects to a data
    SUB socket and a heartbeat REQ socket, and on a background thread
    (`callback`) continuously: decodes incoming raw-sample buffers,
    filters/spike-encodes them via `self.processor` (see
    utils/utils_processing.py) once a baseline threshold has been
    established, and forwards the resulting spikes to a SpiNNaker
    live-spikes `connection` if one is attached. Also decodes TTL/spike
    events from the plugin, forwarding ground-truth TTLs to SpiNNaker.
    """

    def __init__(self, ip="tcp://localhost", port=5556,buffer_size=1000,
                 sampling_rate=40000,downsample=1000,
                 connection=None,num_samples=20,verbose=False,
                 save_all=False,adapt_threshold=False,processor=None,
                 keep_rest=False,channel=0,scaling_factor=1.0,tolerance_ms=10):
        """
        Parameters
        ----------
        ip : str
            ZMQ endpoint (without port) of the Open Ephys ZMQ Interface
            plugin, e.g. "tcp://localhost".
        port : int
            Data (SUB) socket port; the heartbeat (REQ) socket uses
            `port + 1`.
        buffer_size : int
            Unused directly here (retained for interface compatibility);
            buffering behaviour is controlled by `processor`/`num_samples`.
        sampling_rate : int
            Sampling rate (Hz) of the incoming raw LFP samples.
        downsample : int
            Target sampling rate (Hz) after spike encoding (1000 Hz for
            SpiNNaker compatibility).
        connection : pyNN SpynnakerLiveSpikesConnection, optional
            If given, encoded spikes and ground-truth TTLs are forwarded
            to this SpiNNaker live connection.
        num_samples : int
            Buffer size (ms) processed per callback iteration.
        verbose : bool
            If True, prints extra diagnostic output (e.g. detected TTLs).
        save_all : bool
            If True, appends every processed buffer's UP/DOWN spikes,
            filtered signal, and raw signal to `self.up_down`,
            `self.filtered`, `self.unfiltered` (for offline plotting).
        adapt_threshold : bool
            Whether the baseline threshold keeps adapting after the
            initial calibration window (see `BaselineCalculator`).
        processor : object, optional
            Custom signal processor implementing `.process()` /
            `.up_down_spikes()` / `.convert_to_spike_times()`. Defaults to
            `SignalProcessor_nobuffer` (100-250 Hz bandpass + UP/DOWN
            threshold-crossing encoding), the processor used for ripple
            detection.
        keep_rest : bool
            Passed to the default processor: whether to carry over leftover
            samples that don't fill a full buffer to the next iteration.
        channel : int
            0-indexed channel number to process; buffers for other
            channels are ignored.
        scaling_factor : float
            Multiplier applied to the adaptive threshold used for UP/DOWN
            spike encoding.
        tolerance_ms : int
            Extra buffer margin (ms) reserved for the ground-truth TTL
            channel in the SpiNNaker input population.
        """
        self._timer = None
        self.is_running = False
        self.context = zmq.Context()
        self.heartbeat_socket = None
        self.data_socket = None
        self.poller = zmq.Poller()
        self.ip = ip
        self.port = port
        self.message_num = 0
        self.socket_waits_reply = False
        self.uuid = str(uuid.uuid4())
        self.app_name = 'SpiNNaker UP-Down Connection ' + self.uuid[:4]
        
        # Initialize important variables
        self.fs=sampling_rate # Sampling rate of incoming data
        self.downsample=downsample # Hz (1 kHz for SpiNNaker compatibility)
        self.value_updown=None # Current value of the UP-DOWN signal
        self.threshold=0 # Initial threshold

        self.up_down=[] # Store UP-DOWN spikes
        self.filtered=[] # Store filtered signal 
        self.unfiltered=[] # Store unfiltered signal
        self.filtered_all=[] 

        self.save_all=save_all # Whether to save all data or not
        self.num_samples=num_samples # Number of samples per buffer
        self.channel=channel # Channel to process
        self.samples_tolerance=self.num_samples+tolerance_ms  

        print(f'App name: {self.app_name}')

        self.connection=connection # SpiNNaker LiveSpikesConnection object
        self.last_heartbeat_time = 0
        self.verbose=verbose
        self.last_reply_time = time.time()

        if processor is None:
            # This processor uses no buffering, processes all data at once + downsamples after converting into spikes.
            # Standard processor used for UP-DOWN detection in the ripple implementation.
            # This also does a couple of ingenious things -> namely keeping excess buffer to process in the next iteration
            print("Using default SignalProcessor_nobuffer")
            self.processor = SignalProcessor_nobuffer(fs=self.fs,
                                                    lowcut=100, 
                                                    highcut=250, 
                                                    target_fs=1000,
                                                    apply_filter=True,
                                                    keep_rest=keep_rest,
                                                    num_samples=self.num_samples,
                                                    refractory_period=0,
                                                    tolerance_ms=tolerance_ms
                                                    )
            baseline_fs=self.processor.fs
        else:
            # provides processor - used for seizure/IISs detection
            print("Using provided processor")
            self.processor=processor
            baseline_fs=self.processor.target_fs

        # Baseline threshold calculator...
        self.baseline = BaselineCalculator(
            downsampled_fs=baseline_fs,
            window_size=0.1,
            sample_ratio=0.25,
            scaling_factor=scaling_factor, # 1 for trained, 3 for simple
            max_duration_sec=20.0,#20  # Collect 20 seconds of data for baseline
            percentile=False,
            verbose=self.verbose,
            adapt_threshold=adapt_threshold,
            overlap=0.5,  # 50 percent overlap for adaptive thresholding 
        )

    def init_socket(self):
        """
        Initialize the data socket
        1. Checks if the data socket is already initialized. If not, it creates a new SUB socket and connects to the specified IP and port.
        ZMQ SUB (Subscriber) sockets are used to receive messages from a publisher. In this case, the TestApp is subscribing to data messages from the ZMQ Interface plugin.
        2. Sets the subscription option to receive all messages (empty subscription). Registers with a poller to monitor incoming data allowing non-blocking threads.
        3. Checks if the heartbeat socket is already initialized. If not, it creates a new REQ socket and connects to the specified IP and port + 1.
        ZMQ REQ (Request) sockets are used to send requests and receive replies. In this case, the TestApp is sending heartbeat messages to the ZMQ Interface plugin.
        """
        if not self.data_socket:
            ip_string = f'{self.ip}:{self.port}'
            print("Initializing data socket on " + ip_string)
            self.data_socket = self.context.socket(zmq.SUB)
            self.data_socket.connect(ip_string)

            self.data_socket.setsockopt(zmq.SUBSCRIBE, b'')
            self.poller.register(self.data_socket, zmq.POLLIN)

        if not self.heartbeat_socket:
            ip_string = f'{self.ip}:{self.port + 1}'
            print("Initializing heartbeat socket on " + ip_string)
            self.heartbeat_socket = self.context.socket(zmq.REQ)
            self.heartbeat_socket.connect(ip_string)

            self.poller.register(self.heartbeat_socket, zmq.POLLIN)

    def start(self):
        """
        Start the TestApp - initializes sockets and starts the callback thread to handle incoming data and events.
        Periodically checks every 0.5 seconds if the callback thread is alive. If a KeyboardInterrupt is detected, it stops the callback thread and prints the total number of messages received.
        """
        
        self.init_socket()
        """Start the callback thread"""
        self._thread  = Thread(target=self.callback)
        self.message_num = 0

        try:
            self._thread.start()
            while self._thread.is_alive():
                self._thread.join(0.5)
        except KeyboardInterrupt as e:
            print('Keyboard interrupt received, stopping TestApp...')
            print('Total messages received: ', self.message_num)
            self.stop()

    def send_heartbeat(self):
        """Sends heartbeat message to ZMQ Interface,
           to indicate that the app is alive
        """

        d = {'application': self.app_name,
             'uuid': self.uuid,
             'type': 'heartbeat'}
        j_msg = json.dumps(d)
        # print("sending heartbeat")
        self.heartbeat_socket.send(j_msg.encode('utf-8'))
        self.last_heartbeat_time = time.time()
        self.socket_waits_reply = True

    def callback(self):
        """
        Main receive loop, run on its own thread (started by `start()`).
        Repeatedly: sends/checks heartbeats (reconnecting the data socket
        if replies stall for too long, per the ZeroMQ "lazy pirate"
        pattern), then polls the data socket for new messages and
        dispatches by `header['type']`:

        - 'data': decodes the raw sample buffer for `self.channel`,
          filters it via `self.processor`, feeds it to the baseline
          threshold calculator until ready, then spike-encodes it and
          forwards the resulting spikes to `self.connection` (if set).
        - 'event': decodes an `Event`; once the baseline is ready, a
          ground-truth TTL (rising edge on line 0) is forwarded to
          `self.connection` as a spike on the dedicated GT input neuron.
        - 'spike': decodes and prints a `Spike` (sorted-unit spikes are
          not otherwise used by the closed-loop pipeline).

        Runs until `self._thread.alive` is set to False by `stop()`.
        """
        self._thread = current_thread()
        self._thread.alive = True
        # if not hasattr(self, 'profiler'):
        #     self.profiler = cProfile.Profile()
        #     self.profiler.enable()

        while self._thread.alive:

            if (time.time() - self.last_heartbeat_time) > 2.:

                if self.socket_waits_reply:
                    print("heartbeat haven't got reply, retrying...")

                    self.last_heartbeat_time += 1.

                    if (time.time() - self.last_reply_time) > 10.:
                        # reconnecting the socket as per
                        # the "lazy pirate" pattern (see the ZeroMQ guide)
                        print("connection lost, trying to reconnect")
                        self.poller.unregister(self.data_socket)
                        self.data_socket.close()
                        self.data_socket = None
                        self.init_socket()
                        self.socket_waits_reply = False
                        self.last_reply_time = time.time()
                else:
                    self.send_heartbeat()

            # check poller
            socks = dict(self.poller.poll(0)) # was 1 before

            if not socks:
                continue

            if self.data_socket in socks:
                try:
                    message = self.data_socket.recv_multipart(zmq.NOBLOCK)
                except zmq.ZMQError as err:
                    print("got error: {0}".format(err))
                    break

                if message:
                    self.message_num += 1

                    if len(message) < 2:
                        print("no frames for message: ", message[0])
                    try:
                        header = json.loads(message[1].decode('utf-8'))
                    except ValueError as e:
                        print("ValueError: ", e)
                        print(message[1])

                    if header['message_num'] != self.message_num:
                        print("Missed a message at number", self.message_num)

                    self.message_num = header['message_num']

                    if header['type'] == 'data':
                        c = header['content']
                        num_samples = c['num_samples']
                        channel_num = c['channel_num']
                        sample_rate = c['sample_rate']

                        # Channel number (0 idx)
                        if channel_num == self.channel:
                            try:
                                n_arr = np.frombuffer(message[2],
                                                        dtype=np.float32) # Convert raw bytes to numpy array 1D
                                n_arr = np.reshape(n_arr, num_samples) # Redundant - made to ensure shape is correct
                                # print(n_arr.shape)
                                if num_samples > 0:
                                    filtered = self.processor.process(n_arr) # filters the signal (based on the processor settings)
                                    
                                    # if self.save_all:
                                    #     self.unfiltered.append(n_arr)
                            
                                    # If baseline threshold not ready, update it with the new buffer
                                    if not self.baseline.is_ready():
                                        self.baseline.update(filtered) # Update baseline with filtered data, then calculate the baseline when the required duration is reached
                                        if self.baseline.is_ready():
                                            print("✅ Baseline threshold calculated:", self.baseline.get_threshold())
                                            if self.connection: # If connection, signalize ready
                                                self.connection.send_spike(label="sender",neuron_id=(self.samples_tolerance*2),send_full_keys=True)
                                    else:
                                        if self.baseline.adapt_threshold: # If adaptive thresholding is enabled, continuously update the baseline
                                            self.baseline.update(filtered)
                                        spikified,self.value_updown=self.processor.up_down_spikes(filtered, self.baseline.get_threshold(),value=self.value_updown) # Convert filtered signal into UP-DOWN spikes based on threshold

                                        # print(spikified.shape)
                                        if self.save_all:
                                            self.up_down.append(spikified)
                                            self.filtered.append(filtered)
                                            self.unfiltered.append(n_arr)
                                        
                                        neuron_ids=self.processor.convert_to_spike_times(spikified) # Use the processor method to convert to spike times

                                        if self.connection:
                                            self.connection.send_spikes(label="sender",neuron_ids=neuron_ids,send_full_keys=True)
                                        

                            except IndexError as e:
                                print(e)
                                print(header)
                                print(message[1])
                                if len(message) > 2:
                                    print(len(message[2]))
                                else:
                                    print("only one frame???")

                    elif header['type'] == 'event':

                        if header['data_size'] > 0:
                            event = Event(header['content'],
                                                    message[2])
                        else:
                            event = Event(header['content'])
                        
                        # HANDLE TTLs
                        if event.type == "TTL":
                            if self.baseline.is_ready():
                                if event.event_state==1 and event.event_line==0: # Send GT TTLs to SpiNNaker as spikes, using the last neuron of the input population
                                    if self.connection:
                                        self.connection.send_spike(label="sender",neuron_id=self.samples_tolerance*2,send_full_keys=False)
                                    if self.verbose:
                                        print(f" Ripple Event | Line: {event.event_line} | State: {event.event_state} | Sample: {event.sample_num}")

                    elif header['type'] == 'spike':
                        spike = Spike(header['spike'],
                                                    message[2])
                        print(spike)
                    else:
                        raise ValueError("message type unknown")
                else:
                    print("No data in message, breaking")

            elif self.heartbeat_socket in socks and self.socket_waits_reply:
                message = self.heartbeat_socket.recv()
                # print(f'Heartbeat reply: {message}')
                if self.socket_waits_reply:
                    self.socket_waits_reply = False
                else:
                    print("Received reply before sending a message?")

    def stop(self):
        """Stop the callback thread and clean up sockets"""
        self.is_running = False
        print("Stopping TestApp...")

        # Signal the callback thread to exit
        if hasattr(self._thread, 'alive'):
            self._thread.alive = False

        # Join the thread if it's still running
        if self._thread and self._thread.is_alive():
            print("Waiting for callback thread to exit...")
            self._thread.join(timeout=2.0)
            print("Callback thread exited.")

        # Now safely clean up sockets
        if self.data_socket:
            try:
                self.poller.unregister(self.data_socket)
            except Exception as e:
                print(f"Warning: could not unregister data socket: {e}")
            self.data_socket.close()
            self.data_socket = None

        if self.heartbeat_socket:
            try:
                self.poller.unregister(self.heartbeat_socket)
            except Exception as e:
                print(f"Warning: could not unregister heartbeat socket: {e}")
            self.heartbeat_socket.close()
            self.heartbeat_socket = None

        self.context.term()
        if hasattr(self, 'profiler'):
            self.profiler.disable()
            self.profiler.dump_stats(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_app_profile.prof'))
        print("TestApp stopped.")

def wait_for_enter(app):
    """Block until Enter is pressed, then call `app.stop()`. Meant to be run
    on its own daemon thread so the main thread can call `app.start()`
    (which blocks until the app is stopped) — see the `__main__` block
    below."""
    input("Press Enter to stop...\n")
    app.stop()

def plot_test_sg2(filtered,up_down,sampling_rate):
    """
    Plots high-res filtered signal and low-res spike activity on shared time axis (ms).

    Parameters:
        spikes_received (np.ndarray): Timestamps (in ms) where spikes were received (1 kHz).
        sync_received (int or list): Time(s) in ms where sync occurred.
        filtered (np.ndarray): High-resolution signal (30 kHz).
        up_down (np.ndarray): Shape (T, 2), with [:,0]=UP and [:,1]=DOWN spikes (1 kHz).
        sampling_rate (int): Sampling rate of `filtered` (e.g., 30000).
    """
    print("Plotting spikes...")
    max_len = max(buffer.shape[0] for buffer in up_down)
    min_len = min(buffer.shape[0] for buffer in up_down)
    print("Max length of up_down buffers:", max_len)
    print("Min length of up_down buffers:", min_len)

    filtered = np.concatenate(filtered, axis=0)
    up_down = np.concatenate(up_down, axis=0)   


    print("Filtered shape:",filtered.shape)
    print("Up_down shape:",up_down.shape)
    

    time_30k = np.arange(len(filtered)) / (sampling_rate / 1000) # + sync_spike # Convert samples to ms
    time_1k = np.arange(len(up_down)) # + sync_spike # 1 ms steps for spike train

    fig, ax = plt.subplots(figsize=(12, 4))

    # Plot high-resolution filtered signal
    ax.plot(time_30k, filtered, color='gray', label='Filtered signal (30 kHz)')


    # Plot UP and DOWN spikes on top
    mean_filtered = np.mean(filtered)
    peak_filtered = np.max(filtered)
    trough_filtered = np.min(filtered)

    ax.vlines(time_1k[up_down[:, 0] == 1],peak_filtered/2,peak_filtered/1.5, color='r', label='UP spikes',alpha=0.3)
    ax.vlines(time_1k[up_down[:, 1] == 1],trough_filtered/1.5,trough_filtered/2, color='b', label='DOWN spikes',alpha=0.3)

    # # Plot received spikes
    # ax.scatter(spikes_output, np.ones_like(spikes_output) * np.min(filtered)*0.5,color='purple', label='Output Spikes', alpha=1)
    #     # Add shaded ripple zones: each ripple lasts `ripple_duration` ms
    # ripple_duration = 100  # in milliseconds

    # if predict_seizures and len(spikes_seizures)>0:
    #         for seizure_start in spikes_seizures:
    #             ax.fill_between(
    #                 [seizure_start-5000, seizure_start + 5000],
    #                 y1=trough_filtered,  # or mean_filtered - range, if preferred
    #                 y2=peak_filtered,
    #                 color='purple',
    #                 alpha=0.2,
    #                 label='Predicted Seizure' if seizure_start == spikes_seizures[0] else None  # Only label first for legend
    #             )

    # for ripple_start in spikes_ripples[1:]:
    #     ax.fill_between(
    #         [ripple_start, ripple_start + ripple_duration],
    #         y1=trough_filtered,  # or mean_filtered - range, if preferred
    #         y2=peak_filtered,
    #         color='green',
    #         alpha=0.2,
    #         label='Ripple' if ripple_start == spikes_ripples[1] else None  # Only label first for legend
    #     )   


    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Amplitude')
    ax.set_title('High-Resolution Signal and Spikes')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show(block=False)   

if __name__ == "__main__":
    app = TestApp(adapt_threshold=True,save_all=True,sampling_rate=30000)

    # Spawn a background thread just for input()
    stopper = Thread(target=wait_for_enter, args=(app,), daemon=True)
    stopper.start()

    # This will block until app.stop() makes the thread exit
    app.start()

    plot_test_sg2(app.filtered, app.up_down, app.fs)
    input("Press Enter to close plots...\n")
