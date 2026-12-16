import random
import numpy as np
import torch

# --- Set seeds for reproducibility ---
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensures deterministic behavior (optional, but slows things down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False