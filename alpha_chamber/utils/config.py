import yaml
import os
import numpy as np

def load_config(config_path: str = "config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config
    else:
        # Return default configuration if file not found
        return {"memory": {"max_usage_bytes": 500000000, "max_usage_per_chunk_bytes": 100000000}}

CONFIG = load_config()

INT_DTYPE = np.int16
INT_BYTES = INT_DTYPE().itemsize

FLOAT_DTYPE = np.float64
FLOAT_BYTES = FLOAT_DTYPE().itemsize