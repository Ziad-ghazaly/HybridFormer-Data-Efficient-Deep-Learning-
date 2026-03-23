"""
Dataset and Data Augmentation Module

This module implements PyTorch Dataset classes and data augmentation
techniques for EEG motor imagery classification.

Author: Research Team
"""

import random
import numpy as np
import torch
from torch.utils.data import Dataset


class HighGammaDataset(Dataset):
    """
    PyTorch Dataset for high-gamma band power EEG data.
    
    Parameters
    ----------
    X : ndarray, shape (n_samples, n_channels, n_times, n_bands)
        Preprocessed EEG data with extracted high-gamma features.
    y : ndarray, shape (n_samples,)
        Class labels for each sample.
    
    Attributes
    ----------
    X : ndarray
        EEG data array.
    y : ndarray
        Label array.
    
    Notes
    -----
    The dataset automatically handles:
    - Truncation of trials longer than 400 timepoints
    - Zero-padding of trials shorter than 400 timepoints
    - Conversion to PyTorch tensors
    
    This class assumes data has already been normalized during
    preprocessing or in the training pipeline.
    """
    
    def __init__(self, X, y):
        """
        Initialize the dataset.
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_channels, n_times, n_bands)
            EEG data array.
        y : ndarray, shape (n_samples,)
            Label array.
        """
        self.X = X
        self.y = y
    
    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.X)
    
    def __getitem__(self, idx):
        """
        Get a single sample from the dataset.
        
        Parameters
        ----------
        idx : int
            Index of the sample to retrieve.
        
        Returns
        -------
        x : torch.Tensor, shape (n_channels, 400, n_bands)
            EEG data tensor (padded/truncated to 400 timepoints).
        y : torch.Tensor, shape ()
            Class label as scalar tensor.
        """
        x = self.X[idx]
        
        # Truncate if too long
        if x.shape[1] > 400:
            x = x[:, :400, :]
        # Pad if too short
        elif x.shape[1] < 400:
            pad = np.zeros((x.shape[0], 400, x.shape[2]), dtype=np.float32)
            pad[:, :x.shape[1], :] = x
            x = pad
        
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long)
        )


class EEGAugmenter:
    """
    Data augmentation for EEG motor imagery signals.
    
    Parameters
    ----------
    temporal_shift_range : int, default=20
        Maximum temporal shift in samples (both directions).
    temporal_mask_prob : float, default=0.1
        Proportion of temporal samples to mask (10% by default).
    
    Attributes
    ----------
    temporal_shift_range : int
        Range for temporal shifting augmentation.
    temporal_mask_prob : float
        Probability parameter for temporal masking.
    
    Notes
    -----
    Augmentation techniques implemented:
    1. Temporal Shifting: Circular shift of the time series
    2. Temporal Masking: Zero out random temporal segments
    
    These augmentations help the model learn temporal invariance
    and improve generalization to new subjects.
    
    Augmentation is applied ONLY to training data, never to
    validation or test data, to prevent data leakage.
    """
    
    def __init__(self, temporal_shift_range=20, temporal_mask_prob=0.1):
        """
        Initialize the augmenter with specified parameters.
        
        Parameters
        ----------
        temporal_shift_range : int
            Maximum shift in timepoints (±).
        temporal_mask_prob : float
            Fraction of timepoints to mask (0.0 to 1.0).
        """
        self.temporal_shift_range = temporal_shift_range
        self.temporal_mask_prob = temporal_mask_prob
    
    def _temporal_shift(self, X):
        """
        Apply random temporal shift to EEG data.
        
        Parameters
        ----------
        X : ndarray, shape (n_channels, n_times, n_bands)
            Single trial EEG data.
        
        Returns
        -------
        ndarray, shape (n_channels, n_times, n_bands)
            Temporally shifted EEG data.
        
        Notes
        -----
        Uses circular shift (np.roll) to preserve temporal structure
        while introducing invariance to exact timing.
        """
        shift = np.random.randint(-self.temporal_shift_range, self.temporal_shift_range)
        return np.roll(X, shift, axis=1)
    
    def _temporal_masking(self, X):
        """
        Apply random temporal masking to EEG data.
        
        Parameters
        ----------
        X : ndarray, shape (n_channels, n_times, n_bands)
            Single trial EEG data.
        
        Returns
        -------
        ndarray, shape (n_channels, n_times, n_bands)
            EEG data with random temporal segment masked (set to zero).
        
        Notes
        -----
        This technique encourages the model to not rely on specific
        temporal segments and improves robustness.
        """
        mask_len = int(X.shape[1] * self.temporal_mask_prob)
        start = np.random.randint(0, max(1, X.shape[1] - mask_len))
        X[:, start:start + mask_len, :] = 0
        return X
    
    def augment(self, X, y=None, augment_prob=0.3):
        """
        Apply augmentation to a batch of EEG data.
        
        Parameters
        ----------
        X : ndarray, shape (n_samples, n_channels, n_times, n_bands)
            Batch of EEG data to augment.
        y : ndarray, shape (n_samples,), optional
            Labels (returned unchanged if provided).
        augment_prob : float, default=0.3
            Probability of applying each augmentation to each sample.
        
        Returns
        -------
        X_aug : ndarray, shape (n_samples, n_channels, n_times, n_bands)
            Augmented EEG data.
        y : ndarray, shape (n_samples,) or None
            Labels (unchanged).
        
        Notes
        -----
        Each augmentation technique is applied independently with
        probability augment_prob. This means:
        - Some samples may receive no augmentation
        - Some samples may receive one augmentation
        - Some samples may receive both augmentations
        
        This stochastic approach provides diverse augmented samples
        while maintaining most of the original signal structure.
        """
        X_aug = X.copy()
        
        for i in range(len(X_aug)):
            # Apply temporal shift with probability augment_prob
            if random.random() < augment_prob:
                X_aug[i] = self._temporal_shift(X_aug[i])
            
            # Apply temporal masking with probability augment_prob
            if random.random() < augment_prob:
                X_aug[i] = self._temporal_masking(X_aug[i])
        
        return X_aug, y.copy() if y is not None else None
