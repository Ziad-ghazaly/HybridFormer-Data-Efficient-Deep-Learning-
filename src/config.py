"""
Configuration Module for EEG Motor Imagery Classification

This module contains all configuration parameters for the EEG classification pipeline,
including model hyperparameters, data preprocessing settings, and file paths.

Author: Research Team
"""

import os
import random
import numpy as np
import torch


# Reproducibility seed for all random number generators
SEED = 42

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_reproducibility(seed=SEED):
    """
    Set random seeds for reproducibility across all libraries.
    
    Parameters
    ----------
    seed : int
        Random seed value for reproducibility.
    
    Notes
    -----
    This function ensures deterministic behavior across:
    - Python's random module
    - NumPy's random number generator
    - PyTorch's random number generators (CPU and CUDA)
    - cuDNN backend operations
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Configuration dictionary containing all experimental parameters
CONFIG = {
    # Random seed and device
    "seed": SEED,
    "device": DEVICE,
    
    # Training hyperparameters
    "batch_size": 32,
    "num_epochs": 30,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "patience": 10,
    
    # Data configuration
    "num_classes": 4,
    "num_channels": 128,
    "num_subbands": 4,
    "input_timepoints": 400,
    
    # Data augmentation parameters
    "augment_prob": 0.3,
    "temporal_shift_range": 20,
    "temporal_mask_prob": 0.1,
    
    "train_dir": os.getenv("HG_TRAIN_DIR", "data/train"),
    "test_dir": os.getenv("HG_TEST_DIR", "data/test"),
    # Output directory
    "output_dir": "outputs"
}


def initialize_environment():
    """
    Initialize the experimental environment.
    
    This function:
    1. Sets reproducibility parameters
    2. Creates output directories
    3. Prints configuration summary
    
    Returns
    -------
    dict
        Configuration dictionary
    """
    set_reproducibility(CONFIG["seed"])
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    
    print(f"Device: {CONFIG['device']}")
    print(f"Random seed: {CONFIG['seed']}")
    print(f"Output directory: {CONFIG['output_dir']}")
    
    return CONFIG
