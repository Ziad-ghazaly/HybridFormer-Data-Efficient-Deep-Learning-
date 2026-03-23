"""
Main Execution Script for EEG Motor Imagery Classification

This script orchestrates the complete experimental pipeline including:
- Data loading
- LOSO cross-validation
- Statistical comparison of models

Usage:
    python main.py

Author: Research Team
"""

import numpy as np
from scipy import stats

from config import initialize_environment, CONFIG
from main.preprocessing import load_dataset_with_subjects
from loso import run_loso_cv


def main():
    """
    Main execution function for EEG classification experiments.
    
    Pipeline:
    1. Initialize environment and set reproducibility
    2. Load preprocessed EEG data with subject tracking
    3. Run LOSO cross-validation for each model variant
    4. Perform statistical comparisons between models
    5. Save all results to disk
    
    Notes
    -----
    The experiment compares four model variants:
    - HybridFormer without augmentation
    - HybridFormer with augmentation
    - Transformer baseline with augmentation
    - CNN-LSTM baseline (optional, uncomment to run)
    
    Statistical tests use paired t-tests since the same subjects
    are evaluated across all models (paired design).
    """
    # Initialize environment
    print("="*80)
    print("EEG MOTOR IMAGERY CLASSIFICATION")
    print("="*80)
    
    config = initialize_environment()
    
    # Load datasets
    print("\n" + "="*80)
    print("LOADING DATA")
    print("="*80)
    
    X_train, y_train, subjects_train = load_dataset_with_subjects(
        config["train_dir"],
        cache_path="train_with_subjects.npz"
    )
    
    X_test, y_test, subjects_test = load_dataset_with_subjects(
        config["test_dir"],
        cache_path="test_with_subjects.npz"
    )
    
    # Combine train and test sets for LOSO
    # Adjust subject IDs to ensure no overlap
    subjects_test += subjects_train.max() + 1
    
    X_all = np.concatenate([X_train, X_test], axis=0)
    y_all = np.concatenate([y_train, y_test], axis=0)
    subjects_all = np.concatenate([subjects_train, subjects_test], axis=0)
    
    print(f"\nTotal samples: {len(X_all)}")
    print(f"Total subjects: {len(np.unique(subjects_all))}")
    print(f"Classes: {np.unique(y_all)}")
    print(f"Class distribution: {np.bincount(y_all)}")
    
    # Run LOSO experiments
    print("\n" + "="*80)
    print("RUNNING LOSO CROSS-VALIDATION EXPERIMENTS")
    print("="*80)
    
    # Experiment 1: HybridFormer without augmentation
    print("\nExperiment 1: HybridFormer (No Augmentation)")
    print("-" * 80)
    results_hybrid_no_aug = run_loso_cv(
        X_all, y_all, subjects_all,
        model_type='hybridformer',
        use_aug=False,
        run_only_fold=None  # Set to integer to run specific fold only
    )
    
    # Experiment 2: HybridFormer with augmentation
    print("\nExperiment 2: HybridFormer (With Augmentation)")
    print("-" * 80)
    results_hybrid_aug = run_loso_cv(
        X_all, y_all, subjects_all,
        model_type='hybridformer',
        use_aug=True,
        run_only_fold=None
    )
    
    # Experiment 3: Transformer baseline
    print("\nExperiment 3: Transformer Baseline")
    print("-" * 80)
    results_transformer = run_loso_cv(
        X_all, y_all, subjects_all,
        model_type='transformer',
        use_aug=True,
        run_only_fold=None
    )
    
    # Statistical comparison
    print("\n" + "="*80)
    print("STATISTICAL COMPARISON")
    print("="*80)
    
    # Extract subject-level accuracies
    acc_hybrid_aug = np.array(
        results_hybrid_aug['subject_level_stats']['all_accuracies']
    )
    acc_transformer = np.array(
        results_transformer['subject_level_stats']['all_accuracies']
    )
    
    # Paired t-test (appropriate since same subjects tested on both models)
    t_stat, p_value = stats.ttest_rel(acc_hybrid_aug, acc_transformer)
    
    # Effect size (Cohen's d for paired samples)
    diff = acc_hybrid_aug - acc_transformer
    cohens_d = np.mean(diff) / np.std(diff, ddof=1)
    
    print(f"\nHybridFormer (Aug) vs Transformer Baseline:")
    print(f"  HybridFormer: {acc_hybrid_aug.mean():.4f} ± {acc_hybrid_aug.std():.4f}")
    print(f"  Transformer:  {acc_transformer.mean():.4f} ± {acc_transformer.std():.4f}")
    print(f"  Mean difference: {np.mean(diff):.4f}")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_value:.4f}")
    print(f"  Cohen's d: {cohens_d:.4f}")
    print(f"  Significant (p<0.05): {p_value < 0.05}")
    
    # Interpretation of effect size
    if abs(cohens_d) < 0.2:
        effect = "negligible"
    elif abs(cohens_d) < 0.5:
        effect = "small"
    elif abs(cohens_d) < 0.8:
        effect = "medium"
    else:
        effect = "large"
    
    print(f"  Effect size: {effect}")
    
    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY OF RESULTS")
    print("="*80)
    print(f"{'Model':<30} {'Mean Acc':<12} {'Std':<10} {'95% CI':<25}")
    print("-" * 80)
    
    for results, label in [
        (results_hybrid_no_aug, "HybridFormer (No Aug)"),
        (results_hybrid_aug, "HybridFormer (Aug)"),
        (results_transformer, "Transformer Baseline")
    ]:
        stats_dict = results['subject_level_stats']
        print(f"{label:<30} "
              f"{stats_dict['mean_accuracy']:>6.4f}       "
              f"{stats_dict['std_accuracy']:>6.4f}    "
              f"[{stats_dict['ci_95_lower']:.4f}, {stats_dict['ci_95_upper']:.4f}]")
    
    print("="*80)
    print("\nAll experiments completed successfully!")
    print(f"Results saved to: {config['output_dir']}/")
    print("="*80)


if __name__ == "__main__":
    main()
