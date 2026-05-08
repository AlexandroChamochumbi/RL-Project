import yaml
from pathlib import Path


def load_config(path="config.yaml"):
    """Load experiment configuration from a YAML file.

    Parameters
    ----------
    path : str or Path
        Path to the YAML config file.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
