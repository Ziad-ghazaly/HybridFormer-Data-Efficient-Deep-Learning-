"""
Leave-One-Subject-Out Cross-Validation Module

This module implements proper LOSO cross-validation for evaluating
EEG classification models across multiple subjects.

Author: Research Team
"""

import os
import gc
import json
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import LeaveOneGroupOut, train_test_split

from config import CONFIG
from models import EEGHybridFormer, TransformerBaseline
from dataset import HighGammaDataset, EEGAugmenter
from training import train_model, evaluate_model, save_fold_visualizations


def run_loso_cv(X, y, subjects, model_type='hybridformer', use_aug=False, 
                run_only_fold=None, device=None):
    """
    Perform Leave-One-Subject-Out cross-validation.
    
    Parameters
    ----------
    X : ndarray, shape (n_samples, n_channels, n_times, n_bands)
        Full dataset of EEG features.
    y : ndarray, shape (n_samples,)
        Class labels.
    subjects : ndarray, shape (n_samples,)
        Subject ID for each sample.
    model_type : str, default='hybridformer'
        Model architecture: 'hybridformer', 'transformer'
    use_aug : bool, default=False
        Whether to apply data augmentation to training data.
    run_only_fold : int or None, default=None
        If specified, run only this fold number (for testing/debugging).
    device : torch.device or None
        Device to use. If None, uses CONFIG['device'].
    
    Returns
    -------
    results : dict
        Dictionary containing:
        - 'model_type': str, model architecture used
        - 'use_augmentation': bool, whether augmentation was used
        - 'n_subjects': int, number of subjects evaluated
        - 'fold_results': list of dict, per-fold results
        - 'subject_level_stats': dict, aggregate statistics
    
    Notes
    -----
    LOSO Procedure:
    1. For each subject in the dataset:
        a. Use that subject's data as test set
        b. Use all other subjects' data as training set
        c. Split training set into train/validation (80/20)
        d. Apply augmentation only to training split
        e. Train model and evaluate on held-out subject
    2. Compute subject-level statistics (mean, std, 95% CI)
    
    This ensures proper evaluation of cross-subject generalization,
    which is critical for EEG-based brain-computer interfaces.
    
    Key Points:
    - Each test subject is completely unseen during training
    - Augmentation applied AFTER train/val split (no leakage)
    - Results saved incrementally (can resume if interrupted)
    - Confusion matrices and ROC curves saved per fold
    """
    if device is None:
        device = CONFIG['device']
    
    logo = LeaveOneGroupOut()
    n_subjects = len(np.unique(subjects))
    
    print(f"\n{'='*80}")
    print(f"LOSO Cross-Validation: {model_type.upper()}")
    print(f"Augmentation: {use_aug}")
    print(f"Subjects: {n_subjects}")
    print(f"{'='*80}\n")
    
    # Create experiment-specific directory
    exp_dir = f"{CONFIG['output_dir']}/{model_type}_{'aug' if use_aug else 'noaug'}"
    os.makedirs(exp_dir, exist_ok=True)
    
    # Check for existing partial results
    results_file = f"{CONFIG['output_dir']}/{model_type}_loso_results_incremental.json"
    
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            saved_results = json.load(f)
        
        subject_accuracies = saved_results.get('accuracies', [])
        subject_kappas = saved_results.get('kappas', [])
        all_fold_results = saved_results.get('fold_results', [])
        start_fold = len(all_fold_results) + 1
        
        print(f"Resuming from fold {start_fold} "
              f"({len(all_fold_results)} completed folds)")
    else:
        subject_accuracies = []
        subject_kappas = []
        all_fold_results = []
        start_fold = 1
        print("Starting fresh")
    
    # Initialize augmenter if needed
    augmenter = EEGAugmenter() if use_aug else None
    
    # LOSO loop
    fold_id = 0
    
    for fold_id, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups=subjects), start=1
    ):
        # Skip if not running this fold
        if run_only_fold is not None and fold_id != run_only_fold:
            continue
        
        # Skip already completed folds
        if fold_id < start_fold:
            continue
        
        test_subject = subjects[test_idx[0]]
        
        if run_only_fold is not None:
            print(f"Running Only Fold {fold_id} (Subject {test_subject})")
        else:
            print(f"Fold {fold_id}/{n_subjects} - Test Subject {test_subject}")
        
        # Split data into train and test
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Further split training data into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=0.2,
            stratify=y_train,
            random_state=CONFIG['seed']
        )
        
        # Apply augmentation (only to training split)
        if use_aug:
            X_train, y_train = augmenter.augment(
                X_train, y_train,
                augment_prob=CONFIG["augment_prob"]
            )
        
        # Create datasets
        train_ds = HighGammaDataset(X_train, y_train)
        val_ds = HighGammaDataset(X_val, y_val)
        test_ds = HighGammaDataset(X_test, y_test)
        
        # Create data loaders
        train_loader = DataLoader(
            train_ds,
            batch_size=CONFIG["batch_size"],
            shuffle=True
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=CONFIG["batch_size"]
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=CONFIG["batch_size"]
        )
        
        # Initialize model
        if model_type == 'hybridformer':
            model = EEGHybridFormer(
                n_channels=CONFIG["num_channels"],
                n_subbands=CONFIG["num_subbands"],
                n_classes=CONFIG["num_classes"],
                dropout=CONFIG["dropout"]
            ).to(device)
        
        elif model_type == 'transformer':
            model = TransformerBaseline(
                n_channels=CONFIG["num_channels"],
                n_subbands=CONFIG["num_subbands"],
                n_classes=CONFIG["num_classes"],
                dropout=CONFIG["dropout"]
            ).to(device)
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        model, history = train_model(
            model, train_loader, val_loader, device,
            epochs=CONFIG["num_epochs"],
            lr=CONFIG["learning_rate"],
            weight_decay=CONFIG["weight_decay"],
            patience=CONFIG["patience"]
        )
        
        # Evaluate on test set (held-out subject)
        test_acc, test_preds, test_labels, test_probs, test_kappa = \
            evaluate_model(model, test_loader, device)
        
        print(f"  Test Acc: {test_acc:.4f}, Kappa: {test_kappa:.4f}\n")
        
        # Save visualizations
        macro_auc, class_auc = save_fold_visualizations(
            test_labels, test_preds, test_probs,
            fold_id, exp_dir, CONFIG["num_classes"]
        )
        
        # Store fold results
        subject_accuracies.append(test_acc)
        subject_kappas.append(test_kappa)
        
        all_fold_results.append({
            'fold': fold_id,
            'subject': int(test_subject),
            'accuracy': float(test_acc),
            'kappa': float(test_kappa),
            'macro_auc': float(macro_auc),
            'class_auc': {str(i): float(class_auc[i]) for i in class_auc}
        })
        
        # Save incremental results
        incremental_results = {
            'model_type': model_type,
            'use_augmentation': use_aug,
            'n_subjects_total': n_subjects,
            'n_folds_completed': len(all_fold_results),
            'accuracies': subject_accuracies,
            'kappas': subject_kappas,
            'fold_results': all_fold_results,
            'last_updated': datetime.now().isoformat()
        }
        
        with open(results_file, 'w') as f:
            json.dump(incremental_results, f, indent=4)
        
        print(f"Progress saved ({len(all_fold_results)}/{n_subjects} folds)")
        
        # Memory cleanup
        del model, train_ds, val_ds, test_ds
        del train_loader, val_loader, test_loader
        del X_train, X_val, X_test, y_train, y_val, y_test
        
        gc.collect()
        torch.cuda.empty_cache()
    
    # Compute final statistics
    subject_accuracies = np.array(subject_accuracies)
    subject_kappas = np.array(subject_kappas)
    
    mean_acc = subject_accuracies.mean()
    std_acc = subject_accuracies.std(ddof=1)
    sem_acc = std_acc / np.sqrt(len(subject_accuracies))
    ci_95 = 1.96 * sem_acc
    
    print(f"\n{'='*80}")
    print(f"SUBJECT-LEVEL RESULTS ({model_type.upper()})")
    print(f"{'='*80}")
    print(f"Completed folds: {len(all_fold_results)}/{n_subjects}")
    print(f"Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"95% CI: [{mean_acc - ci_95:.4f}, {mean_acc + ci_95:.4f}]")
    print(f"Mean Kappa: {subject_kappas.mean():.4f}")
    print(f"{'='*80}\n")
    
    # Save final results
    final_results = {
        'model_type': model_type,
        'use_augmentation': use_aug,
        'n_subjects': len(subject_accuracies),
        'fold_results': all_fold_results,
        'subject_level_stats': {
            'mean_accuracy': float(mean_acc),
            'std_accuracy': float(std_acc),
            'ci_95_lower': float(mean_acc - ci_95),
            'ci_95_upper': float(mean_acc + ci_95),
            'mean_kappa': float(subject_kappas.mean()),
            'all_accuracies': subject_accuracies.tolist()
        }
    }
    
    with open(f"{CONFIG['output_dir']}/{model_type}_loso_results_FINAL.json", 'w') as f:
        json.dump(final_results, f, indent=4)
    
    return final_results
