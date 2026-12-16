"""
ArduinoController: minimal serial interface to the Arduino running arduino_out_event.ino
(set the pulse width with "W<us>", fire a pulse with "t").
"""
import serial
import time

class ArduinoController:
    """
    Simple interface for communicating with an Arduino over a serial port.

    The Arduino firmware accepts two commands:
        W<number>  -> Set the stimulation pulse width (in microseconds).
        t          -> Trigger a stimulation pulse using the configured width.
    """

    def __init__(self, port='COM3', baudrate=115200):
        """
        Initialize the serial connection to the Arduino.

        Parameters
        ----------
        port : str, default='COM3'
        baudrate : int, default=115200
        """
        if port is not None:
            self.arduino = serial.Serial(port, baudrate, timeout=1)
            time.sleep(2)  # Allow the Arduino to reset after opening the port

    def set_pulse_width(self, microseconds):
        """
        Set the stimulation pulse width.
        microseconds : int
            Pulse duration in microseconds.
        """
        cmd = f"W{microseconds}\n".encode()
        if hasattr(self, 'arduino'):
            self.arduino.write(cmd)

    def trigger(self):
        """
        Send a trigger command to the Arduino.
        """
        if hasattr(self, 'arduino'):
            self.arduino.write(b"t\n")

    def close(self):
        """Close the serial port."""
        if hasattr(self, 'arduino') and self.arduino.is_open:
            self.arduino.close()
            print("Closed Arduino serial port.")