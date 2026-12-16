"""
Arduino_Network: same closed-loop SpiNNaker SNN as Trained_Network, but
triggers an Arduino digital-pulse output (via ArduinoController) instead of
an Open Ephys TTL. See run_arduino.py for the entry point.
"""

from run_with_trained_net.trained_network import Trained_Network
from run_with_arduino.arduino_controller import ArduinoController


class Arduino_Network(Trained_Network):
    """
    Class to run a closed-loop SNN on SpiNNaker that triggers an Arduino digital output instead of an Open Ephys TTL.
    Network building, Open Ephys start/stop (HTTP server) and the ZMQ TestApp are inherited from
    Trained_Network / NetworkRunner; only the output side changes.
    """
    def __init__(self, num_samples, sampling_rate, COM="COM3", pulse_width_us=10, **kwargs):
        """
        Parameters
        ----------
        num_samples, sampling_rate, **kwargs
            Same meaning as in Trained_Network / NetworkRunner (prefix, gain,
            threshold, channel, record, auto_stop, stop_time_s, parent,
            oe_gui_ip, zmq_ip, zmq_port, ...). The Open Ephys TTL-only
            parameters (ttl_line, network_control_*, event_listener_*) are
            ignored, since no NetworkControl / TTL_EventListener is created.
        COM : str
            Serial port the Arduino is connected on (e.g. "COM3" on
            Windows, "/dev/ttyACM0" on Linux).
        pulse_width_us : float
            Width (us) of the digital pulse the Arduino outputs on a
            ripple detection.
        """
        self.COM=COM
        self.pulse_width_us=pulse_width_us
        super().__init__(num_samples=num_samples, sampling_rate=sampling_rate, **kwargs)

    def load_class_specific(self):
        """
        Open the serial connection to the Arduino (`self.COM`) and
        configure its output pulse width. Called by NetworkRunner.__init__
        before the SpiNNaker network is built. Note this overrides
        Trained_Network.load_class_specific, so the Open Ephys
        NetworkControl/TTL_EventListener it sets up are not created here —
        Arduino_Network drives Arduino output only, not Open Ephys TTLs.
        """
        self.arduino = ArduinoController(self.COM, 115200)
        self.arduino.set_pulse_width(int(self.pulse_width_us))

    def on_stream_start(self):
        """No TTL line / event listener to set up (overrides Trained_Network)."""
        pass

    def on_stop(self):
        """Close the Arduino serial port when the run ends."""
        self.arduino.close()

    def receive_spikes(self, label, time, neuron_ids):
        """
        SpiNNaker live-spikes callback for the `lif_out` population.
        `neuron_id == 0` is the detection neuron: fires the Arduino output
        pulse via `self.arduino.trigger()`. `neuron_id == 1` is the
        baseline/ground-truth neuron, only logged in `spikes_received`.
        Repeated pulses are limited by the 100 ms refractory period of the
        detection neuron (see Trained_Network.make_lif_population).
        """
        for neuron_id in neuron_ids:
            self.spikes_received[neuron_id].append(time)
            if neuron_id == 0 and self.use_app and self.ttl_state==0:
                try:
                    self.arduino.trigger()
                except Exception as e:
                    print(f"Error triggering Arduino: {e}")
