"""
Entry point: closed-loop ripple detection on SpiNNaker with an Open Ephys TTL output.

Open Ephys streams the LFP (ZMQ Interface plugin) -> TestApp (Test_App_OE.py) encodes the detection channel
into UP/DOWN spikes -> the trained SNN (nets/<prefix>.pth) runs on SpiNNaker -> each detection is sent back to
Open Ephys as a TTL event (Network Events plugin, run_with_trained_net/), where it is recorded and can drive outputs.

Requires a SpiNNaker board (pyNN + sPyNNaker) and the Open Ephys GUI open with the closed-loop signal chain loaded
(ZMQ Interface, Network Events and Event Broadcaster plugins). You do not need to press play in the GUI: once
SpiNNaker is ready, this script starts acquisition (or recording, if record=True) through the GUI's HTTP server,
and sets it back to idle at the end. Edit the values marked "EDIT ME" below.
"""
import sys
import os

# Make the closed-loop/ modules importable whatever the working directory is
file_path=os.path.dirname(os.path.abspath(__file__))
if file_path not in sys.path:
    sys.path.insert(0, file_path)

from threading import Thread
from run_with_trained_net.trained_network import Trained_Network
from Test_App_OE import TestApp

if __name__ == "__main__":

    # Run control
    record=True           # True: Open Ephys RECORDS (to the folder set in its Record Node); False: only acquires
    auto_stop=True        # True: stop automatically after stop_time_s; False: stop when Enter is pressed
    stop_time_s=10*60     # run duration (s) when auto_stop=True
    prerecorded_session=None  # optional: Open Ephys folder of a pre-recorded session being replayed through the GUI;
                              # with auto_stop=True and stop_time_s=None the run stops after that session's length
    save_all=False        # keep every processed buffer in memory (net.app.filtered / up_down / unfiltered)

    # Signal encoding
    channel=16            # EDIT ME: detection channel (1-indexed, as in the Open Ephys GUI)
    sampling_rate=30000   # Hz
    buffer_size=3         # buffer size in milliseconds
    tolerance_ms=10
    scaling_factor=1.0    # multiplier of the UP/DOWN encoding threshold
    adapt_threshold=True  # keep adapting the encoding threshold after the initial 20 s baseline
    keep_rest=True
    app=TestApp

    # SNN Parameters
    prefix="best_net_2_SEED1" # trained network .pth file prefix (nets/<prefix>.pth)
    current_gain=1.0      # gain used in the trained network
    threshold=0.8         # LIF firing threshold

    # TTL output
    ttl_duration=100      # TTL duration in milliseconds
    ttl_line=5            # Open Ephys TTL line used for detections

    # Open Ephys connection (defaults: everything on this machine)
    oe_gui_ip="127.0.0.1"          # Open Ephys GUI HTTP server (controls acquire / record / idle)
    zmq_ip="tcp://localhost"       # ZMQ Interface plugin (LFP stream)
    zmq_port=5556                  # ZMQ Interface data port (heartbeat on zmq_port+1)
    network_control_ip="127.0.0.1" # Network Events plugin (receives the detection TTLs)
    network_control_port=59093
    event_listener_ip="127.0.0.1"  # Event Broadcaster plugin (streams TTLs back to Python)
    event_listener_port=12313

    net = Trained_Network(num_samples=buffer_size,sampling_rate=sampling_rate,use_app=True,verbose=False,
                          prefix=prefix,closed_loop=True,save_all=save_all,adapt_threshold=adapt_threshold,record=record,channel=channel-1,
                          gain=current_gain,threshold=threshold,auto_stop=auto_stop,parent=prerecorded_session,scaling_factor=scaling_factor,
                          keep_rest=keep_rest,tolerance_ms=tolerance_ms,stop_time_s=stop_time_s,app=app,ttl_duration=ttl_duration,ttl_line=ttl_line,stdp=False,
                          network_control_ip=network_control_ip,network_control_port=network_control_port,
                          event_listener_ip=event_listener_ip,event_listener_port=event_listener_port,
                          oe_gui_ip=oe_gui_ip,zmq_ip=zmq_ip,zmq_port=zmq_port)

    run_thread = Thread(target=net.run_network, daemon=True)
    stop_thread = Thread(target=net.stop_network, daemon=True)

    run_thread.start()
    stop_thread.start()

    run_thread.join()
    stop_thread.join()
