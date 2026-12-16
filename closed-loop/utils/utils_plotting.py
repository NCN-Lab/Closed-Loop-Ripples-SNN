"""
Plotting and result-saving helpers for closed-loop runs: dumping received
spikes/TTLs to disk for later analysis, and live/offline visualization of
the streamed signal, spikes, and detections.
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
import os
from collections import defaultdict

def save_spikes(net,dataset,prefix,name=None,channel=6,factor=1.75,base_time=5,save_path=None):
    import pickle
    if save_path is None:
        save_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),"Madrid_test","spikes",f"{prefix}")
    else:
        save_path=os.path.join(save_path)
    os.makedirs(save_path, exist_ok=True)
    filename=f"spike_data_{dataset}_{channel}_{factor}_{base_time}.pkl"
    with open(os.path.join(save_path,filename), "wb") as f:
        pickle.dump({
            "spikes_received": net.spikes_received,
            "ttls": net.event_listener.list_TTLs
        }, f)
    print(f"Spike data saved to {filename}.")


def save_spikes_offline(net,name=None,save_path=None,buffer_size=20):
    import pickle
   
    save_path=os.path.join(save_path,"offline",f"{buffer_size}")
    os.makedirs(save_path, exist_ok=True)
    filename=f"spike_data_offline_{name}.pkl"
    with open(os.path.join(save_path,filename), "wb") as f:
        pickle.dump({
            "spikes_received": net.spikes_received,
            "ttls": net.event_listener.list_TTLs
        }, f)
    print(f"Spike data saved to {filename}.")

def save_spikes_sensitivity(net,prefix=None,name=None,save_path=None,buffer_size=20,gain=1,threshold=1.0,extra=False):
    import pickle
    save_dir="spikes_sensitivity_extra" if extra else "spikes_sensitivity"
    save_path=os.path.join(save_path,"sensitivity_analysis",save_dir,f"{prefix}",f"buffer_{buffer_size}",f"{threshold}")
    os.makedirs(save_path, exist_ok=True)
    filename=f"spike_data_{prefix}_{buffer_size}_{threshold}_{gain}_{name}.pkl"
    with open(os.path.join(save_path,filename), "wb") as f:
        pickle.dump({
            "spikes_received": net.spikes_received,
            "ttls": net.event_listener.list_TTLs
        }, f)
    print(f"Spike data saved to {os.path.join(save_path, filename)}.")


def save_ttls_other_methods(net,name=None,save_path=None,buffer_size=20,method=None):
    import pickle
    save_path=os.path.join(save_path, method)
    os.makedirs(save_path, exist_ok=True)
    filename=f"ttls_{method}_{name}.pkl"
    with open(os.path.join(save_path,filename), "wb") as f:
        pickle.dump({
            "ttls": net.event_listener.list_TTLs
        }, f)
    print(f"Spike data saved to {os.path.join(save_path, filename)}.")

def save_spikes_test_daq_offline(net,dataset,threshold=1.0,gain=1.75,base_time=5,save_path=None,daq=False):
    import pickle
    save_path=os.path.join(save_path)
    os.makedirs(save_path, exist_ok=True)
    filename=f"spike_data_{dataset}_thr{threshold}_gain{gain}_buffer{base_time}"
    filename+= "_daq.pkl" if daq else ".pkl"
    with open(os.path.join(save_path,filename), "wb") as f:
        pickle.dump({
            "spikes_received": net.spikes_received,
            "ttls": net.event_listener.list_TTLs,
            "up_dn":net.app.up_down,
        }, f)
    print(f"Spike data saved to {filename}.")