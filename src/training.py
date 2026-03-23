"""
Training and Evaluation Module

This module implements training loops, model evaluation, and
Leave-One-Subject-Out (LOSO) cross-validation for EEG classification.

Author: Research Team
"""

import gc
import json
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.metrics import confusion_matrix, cohen_kappa_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from config import CONFIG
from models import EEGHybridFormer, TransformerBaseline, CNNLSTMBaseline
from dataset import HighGammaDataset, EEGAugmenter


def train_model(model, train_loader, val_loader, device, epochs=30, lr=1e-3, 
                weight_decay=1e-4, patience=10):
    """
    Train a neural network model with early stopping.
    
    Parameters
    ----------
    model : nn.Module
        PyTorch model to train.
    train_loader : DataLoader
        Training data loader.
    val_loader : DataLoader
        Validation data loader.
    device : torch.device
        Device to train on (CPU or CUDA).
    epochs : int, default=30
        Maximum number of training epochs.
    lr : float, default=1e-3
        Learning rate for Adam optimizer.
    weight_decay : float, default=1e-4
        L2 regularization coefficient.
    patience : int, default=10
        Number of epochs to wait for improvement before early stopping.
    
    Returns
    -------
    model : nn.Module
        Trained model with best validation loss weights loaded.
    history : dict
        Training history containing:
        - 'train_loss': list of training losses per epoch
        - 'train_acc': list of training accuracies per epoch
        - 'val_loss': list of validation losses per epoch
        - 'val_acc': list of validation accuracies per epoch
    
    Notes
    -----
    Training features:
    - Adam optimizer with learning rate scheduling
    - ReduceLROnPlateau scheduler (reduces LR when validation loss plateaus)
    - Gradient clipping to prevent exploding gradients
    - Early stopping based on validation loss
    - Best model weights are restored after training
    """
    # Initialize optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5
    )
    
    criterion = nn.CrossEntropyLoss()
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    # Early stopping variables
    best_val_loss = float('inf')
    best_model_state = None
    epochs_no_improve = 0
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        
        for X, y in pbar:
            X, y = X.to(device), y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Track metrics
            total_loss += loss.item() * y.size(0)
            _, predicted = outputs.max(1)
            correct += (predicted == y).sum().item()
            total += y.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{correct/total:.3f}'
            })
        
        train_loss = total_loss / total
        train_acc = correct / total
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                outputs = model(X)
                loss = criterion(outputs, y)
                
                val_loss += loss.item() * y.size(0)
                _, predicted = outputs.max(1)
                val_correct += (predicted == y).sum().item()
                val_total += y.size(0)
        
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}: Train={train_acc:.3f}, "
                  f"Val={val_acc:.3f}, Loss={val_loss:.4f}")
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    # Restore best model
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    return model, history


def evaluate_model(model, loader, device):
    """
    Evaluate model performance on a dataset.
    
    Parameters
    ----------
    model : nn.Module
        Trained PyTorch model.
    loader : DataLoader
        Data loader for evaluation set.
    device : torch.device
        Device to evaluate on.
    
    Returns
    -------
    accuracy : float
        Classification accuracy.
    predictions : ndarray
        Predicted class labels.
    labels : ndarray
        True class labels.
    probabilities : ndarray, shape (n_samples, n_classes)
        Class probabilities for each sample.
    kappa : float
        Cohen's kappa coefficient.
    
    Notes
    -----
    This function computes:
    - Overall classification accuracy
    - Per-sample predictions and probabilities
    - Cohen's kappa (agreement measure accounting for chance)
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            outputs = model(X)
            
            # Get probabilities and predictions
            probs = F.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convert to arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    accuracy = (all_preds == all_labels).mean()
    kappa = cohen_kappa_score(all_labels, all_preds)
    
    return accuracy, all_preds, all_labels, all_probs, kappa


def save_fold_visualizations(test_labels, test_preds, test_probs, fold_id, 
                            exp_dir, num_classes):
    """
    Generate and save confusion matrix and ROC curves for a single fold.
    
    Parameters
    ----------
    test_labels : ndarray
        True labels.
    test_preds : ndarray
        Predicted labels.
    test_probs : ndarray, shape (n_samples, n_classes)
        Class probabilities.
    fold_id : int
        Fold identifier for file naming.
    exp_dir : str
        Directory to save visualizations.
    num_classes : int
        Number of classes.
    
    Notes
    -----
    Generates two plots per fold:
    1. Confusion matrix heatmap
    2. ROC curves for each class and macro-average
    """
    # Confusion matrix
    cm = confusion_matrix(test_labels, test_preds)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - Fold {fold_id}")
    plt.tight_layout()
    plt.savefig(f"{exp_dir}/cm_fold_{fold_id}.png", dpi=300)
    plt.close()
    
    # ROC curves
    y_bin = label_binarize(test_labels, classes=list(range(num_classes)))
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], test_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute macro-average ROC curve
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    
    for i in range(num_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    
    mean_tpr /= num_classes
    macro_auc = auc(all_fpr, mean_tpr)
    
    # Plot
    plt.figure(figsize=(7, 6))
    
    for i in range(num_classes):
        plt.plot(
            fpr[i], tpr[i],
            lw=2,
            label=f"Class {i} AUC={roc_auc[i]:.3f}"
        )
    
    plt.plot(
        all_fpr, mean_tpr,
        linestyle='--',
        color='black',
        linewidth=2,
        label=f"Macro AUC={macro_auc:.3f}"
    )
    
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - Fold {fold_id}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{exp_dir}/roc_fold_{fold_id}.png", dpi=300)
    plt.close()
    
    return macro_auc, roc_auc
