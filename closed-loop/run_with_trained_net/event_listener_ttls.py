"""
TTL_EventListener: listens to the TTL events streamed by Open Ephys (open-ephys-python-tools), used to
record when the closed-loop detections reached the acquisition system.
"""
import inspect
from open_ephys.streaming import EventListener

class TTL_EventListener(EventListener):
    def __init__(self, ip_address="127.0.0.1", port=5557,verbose=False):       
        """
        Initialize the TTL_EventListener.

        Parameters
        ----------
        ip_address : str
            The IP address of the Open Ephys Event Broadcaster.
        port : int, optional
            The port number to connect to (default is 5557).

        """
        super().__init__(ip_address, port)
        self.list_TTLs=[[],[],[]]
        self.baseline_ready=False
        self.verbose=verbose
        print(f"Initialized TTL_EventListener with IP: {ip_address}, Port: {port}")

    def start(self):
        """
        Start listening (blocking; run it on a thread). The released
        open-ephys-python-tools takes the callbacks as arguments of start()
        (otherwise it uses its own default callbacks), while some versions
        call self.ttl_callback / self.spike_callback directly: support both.
        """
        if "ttl_callback" in inspect.signature(EventListener.start).parameters:
            super().start(ttl_callback=self.ttl_callback, spike_callback=self.spike_callback)
        else:
            super().start()

    def spike_callback(self,info):
        """
        Code to run when a spike event is received.

        Parameters
        ----------
        info - dict

        """

        return


    def ttl_callback(self,info):
        """
        Code to run when a TTL event is received.
        """
        if self.verbose:
            print(f"Received TTL event: {info}")
        state=info["state"]
        line=info["line"]
        sample_number=info["sample_number"]
        if self.baseline_ready:
            if state: # if invert - arduino - choose 0
                if self.verbose:
                    print(f"Received TTL event on line {line} with state {state} at sample number {sample_number}")
                if line==0:
                    self.list_TTLs[1].append(sample_number) # Ripple Input
                elif line==4:
                    self.list_TTLs[0].append(sample_number) # Ripple Detection
                elif line==5:
                    self.list_TTLs[2].append(sample_number) # Seizure Detection
        return