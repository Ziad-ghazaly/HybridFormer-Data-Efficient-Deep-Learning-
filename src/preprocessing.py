"""
Data Preprocessing Module for EEG Motor Imagery Classification

This module handles all data preprocessing operations including:
- EEG signal loading and filtering
- High-gamma band power extraction
- Subject tracking for cross-validation
- Data caching for efficiency

Author: Research Team
"""

import os
import gc
import numpy as np
import mne
from scipy.signal import butter, filtfilt
from tqdm import tqdm


def preprocess_raw_128(raw, target_channels=128, l_freq=1.0, h_freq=160.0, resample=500):
    """
    Preprocess raw EEG data to standardized format.
    
    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data object from MNE.
    target_channels : int, default=128
        Target number of EEG channels to retain.
    l_freq : float, default=1.0
        Lower frequency bound for bandpass filter (Hz).
    h_freq : float, default=160.0
        Upper frequency bound for bandpass filter (Hz).
    resample : int, default=500
        Target sampling frequency (Hz).
    
    Returns
    -------
    mne.io.Raw
        Preprocessed raw EEG data.
    
    Raises
    ------
    ValueError
        If the number of available EEG channels is less than target_channels.
    
    Notes
    -----
    Preprocessing steps applied in order:
    1. Select EEG channels only
    2. Reduce to target number of channels
    3. Apply bandpass filter (1-160 Hz)
    4. Resample to 500 Hz if necessary
    5. Apply average reference
    6. Convert to float32 for memory efficiency
    """
    raw.pick_types(eeg=True)
    eeg_channels = raw.ch_names
    
    if len(eeg_channels) < target_channels:
        raise ValueError(f"Insufficient EEG channels: found {len(eeg_channels)}, need {target_channels}")
    elif len(eeg_channels) > target_channels:
        raw.pick_channels(eeg_channels[:target_channels])
    
    raw.load_data()
    raw.filter(l_freq, h_freq, fir_design="firwin")
    
    if raw.info["sfreq"] != resample:
        raw.resample(resample)
    
    raw.set_eeg_reference("average", projection=True)
    raw.apply_proj()
    raw._data = raw._data.astype(np.float32)
    
    return raw


def extract_high_gamma(trial, sfreq, subbands=[(70, 90), (90, 110), (110, 130), (130, 150)]):
    """
    Extract high-gamma band power features from EEG trial.
    
    Parameters
    ----------
    trial : ndarray, shape (n_channels, n_times)
        Single trial EEG data.
    sfreq : float
        Sampling frequency of the data (Hz).
    subbands : list of tuple, default=[(70,90), (90,110), (110,130), (130,150)]
        Frequency ranges for high-gamma sub-bands (Hz).
    
    Returns
    -------
    ndarray, shape (n_channels, n_times, n_bands)
        Log-transformed band power for each channel, timepoint, and frequency band.
    
    Notes
    -----
    Processing pipeline:
    1. Apply 4th-order Butterworth bandpass filter for each sub-band
    2. Compute instantaneous power (squared amplitude)
    3. Apply log10 transform for stability (prevents underflow)
    4. Small epsilon added to prevent log(0)
    
    The log-transform is critical for:
    - Preventing numerical underflow in very small power values
    - Stabilizing variance across different power magnitudes
    - Improving neural network training dynamics
    """
    n_channels, n_times = trial.shape
    n_bands = len(subbands)
    out = np.zeros((n_channels, n_times, n_bands), dtype=np.float32)
    
    nyq = sfreq / 2
    
    for i, (low, high) in enumerate(subbands):
        # Design Butterworth bandpass filter
        b, a = butter(4, [low / nyq, high / nyq], btype='band')
        
        for ch in range(n_channels):
            # Apply zero-phase filter
            filtered = filtfilt(b, a, trial[ch])
            
            # Compute instantaneous power
            power = np.square(filtered)
            
            # Apply log-transform with epsilon for numerical stability
            epsilon = 1e-10
            power_scaled = np.log10(power + epsilon)
            
            out[ch, :, i] = power_scaled.astype(np.float32)
    
    return out


def load_dataset_with_subjects(folder_path, cache_path=None):
    """
    Load EEG dataset with subject tracking for cross-validation.
    
    Parameters
    ----------
    folder_path : str
        Path to directory containing EDF files.
    cache_path : str, optional
        Path to save/load cached preprocessed data (.npz format).
    
    Returns
    -------
    X : ndarray, shape (n_trials, n_channels, n_times, n_bands)
        Preprocessed EEG data with extracted high-gamma features.
    y : ndarray, shape (n_trials,)
        Class labels for each trial.
    subjects : ndarray, shape (n_trials,)
        Subject ID for each trial (for LOSO cross-validation).
    
    Notes
    -----
    Label mapping:
    - 0: Left hand motor imagery
    - 1: Right hand motor imagery
    - 2: Feet motor imagery
    - 3: Rest condition
    
    Caching:
    If cache_path is provided and exists, data is loaded from cache.
    Otherwise, data is processed from EDF files and saved to cache.
    This significantly reduces loading time for repeated experiments.
    
    Memory management:
    Explicit garbage collection is performed after each subject to
    manage memory usage when processing large datasets.
    """
    # Check for cached data
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached dataset: {cache_path}")
        data = np.load(cache_path)
        return data['X'], data['y'], data['subjects']
    
    all_trials = []
    all_labels = []
    all_subjects = []
    
    files = sorted([f for f in os.listdir(folder_path) if f.endswith(".edf")])
    label_mapping = {"left": 0, "right": 1, "feet": 2, "rest": 3}
    
    for subj_id, file in enumerate(tqdm(files, desc="Loading subjects")):
        # Load raw EEG data
        raw = mne.io.read_raw_edf(
            os.path.join(folder_path, file),
            preload=False,
            verbose=False
        )
        
        # Preprocess raw data
        raw = preprocess_raw_128(raw)
        
        # Extract events from annotations
        events, event_id = mne.events_from_annotations(raw)
        
        # Process each event type
        for event_name, event_code in event_id.items():
            for key in label_mapping:
                if key in event_name.lower():
                    # Extract epochs for this condition
                    epochs = mne.Epochs(
                        raw,
                        events,
                        event_id={event_name: event_code},
                        tmin=0,
                        tmax=1.6,
                        baseline=None,
                        preload=True,
                        verbose=False
                    )
                    
                    data = epochs.get_data()
                    
                    # Extract high-gamma features for each trial
                    for trial in data:
                        hg = extract_high_gamma(trial, raw.info["sfreq"])
                        all_trials.append(hg)
                        all_labels.append(label_mapping[key])
                        all_subjects.append(subj_id)
        
        # Memory cleanup
        del raw
        gc.collect()
    
    # Convert to numpy arrays
    X = np.array(all_trials, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)
    subjects = np.array(all_subjects, dtype=np.int64)
    
    print(f"Loaded: {X.shape}, {len(np.unique(subjects))} subjects")
    
    # Save to cache if path provided
    if cache_path:
        np.savez_compressed(cache_path, X=X, y=y, subjects=subjects)
        print(f"Cached to: {cache_path}")
    
    return X, y, subjects
