"""
Agent training utilities.

This module provides functions for training DRL agents on the tyre curing environment.
The main training logic is in scripts/train.py - this module provides supporting functions.
"""

import yaml
from pathlib import Path


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train(*args, **kwargs):
    """
    Training entry point.
    
    For full training functionality, use scripts/train.py
    """
    from scripts.train import train as _train
    return _train(*args, **kwargs)
