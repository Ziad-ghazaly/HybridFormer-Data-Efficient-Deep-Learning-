"""
Neural Network Models for EEG Motor Imagery Classification

This module implements three deep learning architectures:
1. EEGHybridFormer: CNN + BiLSTM + Self-Attention (proposed method)
2. TransformerBaseline: Pure Transformer encoder
3. CNNLSTMBaseline: CNN + BiLSTM without attention

Author: Research Team
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGHybridFormer(nn.Module):
    """
    Hybrid architecture combining CNN, BiLSTM, and attention mechanisms.
    
    Parameters
    ----------
    n_channels : int, default=128
        Number of EEG channels.
    n_subbands : int, default=4
        Number of frequency sub-bands.
    n_classes : int, default=4
        Number of output classes.
    dropout : float, default=0.3
        Dropout probability for regularization.
    
    Architecture
    ------------
    1. Spatial Convolution: 1x1 conv to learn spatial filters
    2. Temporal Convolution: 1x25 conv to capture temporal patterns
    3. Average Pooling: Temporal downsampling (4:1 ratio)
    4. BiLSTM Layer 1: 256-dimensional (128 each direction)
    5. BiLSTM Layer 2: 128-dimensional (64 each direction)
    6. Self-Attention: Applied to LSTM outputs (novelty)
    7. Channel Attention: Squeeze-excitation mechanism
    8. Classification Head: Fully connected layers
    
    Notes
    -----
    Key innovation: Self-attention is applied AFTER BiLSTM processing,
    allowing the model to selectively attend to relevant temporal
    segments identified by the LSTM layers. This differs from standard
    approaches that apply attention before or instead of recurrent layers.
    """
    
    def __init__(self, n_channels=128, n_subbands=4, n_classes=4, dropout=0.3):
        """Initialize the EEGHybridFormer model."""
        super().__init__()
        
        # Spatial convolution layer (learns spatial filters across channels)
        self.spatial_conv = nn.Conv2d(n_channels, 32, kernel_size=(1, 1))
        self.bn1 = nn.BatchNorm2d(32)
        
        # Temporal convolution layer (captures local temporal patterns)
        self.temporal_conv = nn.Conv2d(32, 64, kernel_size=(1, 25), padding=(0, 12))
        self.bn2 = nn.BatchNorm2d(64)
        
        # Pooling layer (reduces temporal dimension by factor of 4)
        # Note: kernel (4, 1) pools HEIGHT (time) not WIDTH (bands)
        self.pool = nn.AvgPool2d(kernel_size=(4, 1), stride=(4, 1))
        self.dropout_spatial = nn.Dropout2d(0.1)
        
        # Bidirectional LSTM layers for sequential modeling
        self.lstm_input_size = 64 * n_subbands
        self.lstm1 = nn.LSTM(
            self.lstm_input_size,
            128,
            batch_first=True,
            bidirectional=True
        )
        self.norm1 = nn.LayerNorm(256)
        
        self.lstm2 = nn.LSTM(
            256,
            64,
            batch_first=True,
            bidirectional=True
        )
        
        # Self-attention mechanism (Q, K, V projections)
        self.q_proj = nn.Linear(128, 128)
        self.k_proj = nn.Linear(128, 128)
        self.v_proj = nn.Linear(128, 128)
        
        # Channel attention (squeeze-excitation)
        self.squeeze = nn.Linear(128, 64)
        self.excite = nn.Linear(64, 128)
        
        # Classification head
        self.fc1 = nn.Linear(128, 256)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, n_classes)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Parameters
        ----------
        x : torch.Tensor, shape (batch, channels, time, bands)
            Input EEG data tensor.
        
        Returns
        -------
        torch.Tensor, shape (batch, n_classes)
            Class logits for each sample in the batch.
        """
        B = x.size(0)
        
        # Convolutional layers: extract spatial-temporal features
        x = F.elu(self.bn1(self.spatial_conv(x)))
        x = F.elu(self.bn2(self.temporal_conv(x)))
        
        # Pooling and dropout
        x = self.pool(x)
        x = self.dropout_spatial(x)
        
        # Reshape for LSTM: (B, C, T, BANDS) -> (B, T, C*BANDS)
        B, C, T, BANDS = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * BANDS)
        
        # Bidirectional LSTM layers
        x, _ = self.lstm1(x)
        x = self.norm1(x)
        x, _ = self.lstm2(x)
        
        # Self-attention mechanism
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(128)
        attn_weights = F.softmax(attn_scores, dim=-1)
        context = torch.matmul(attn_weights, V)
        
        # Channel attention (squeeze-excitation)
        pooled = torch.mean(x, dim=1)
        channel_att = torch.sigmoid(self.excite(F.relu(self.squeeze(pooled))))
        
        # Combine attention outputs
        x = context + x * channel_att.unsqueeze(1)
        
        # Global average pooling
        x = torch.mean(x, dim=1)
        
        # Classification layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        
        return x


class TransformerBaseline(nn.Module):
    """
    Pure Transformer encoder baseline for comparison.
    
    Parameters
    ----------
    n_channels : int, default=128
        Number of EEG channels.
    n_subbands : int, default=4
        Number of frequency sub-bands.
    n_classes : int, default=4
        Number of output classes.
    dropout : float, default=0.3
        Dropout probability for regularization.
    
    Architecture
    ------------
    Input reshape -> Transformer encoder (2 layers) -> Global pooling -> FC
    
    Notes
    -----
    This baseline uses standard Transformer architecture without
    convolutional or recurrent preprocessing. Input dimension is
    calculated as n_channels * n_subbands (e.g., 128 * 4 = 512).
    """
    
    def __init__(self, n_channels=128, n_subbands=4, n_classes=4, dropout=0.3):
        """Initialize the Transformer baseline model."""
        super().__init__()
        
        # Calculate input dimension from channels and bands
        input_dim = n_channels * n_subbands
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=8,
            dim_feedforward=1024,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Classification layer
        self.fc = nn.Linear(input_dim, n_classes)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Parameters
        ----------
        x : torch.Tensor, shape (batch, channels, time, bands)
            Input EEG data tensor.
        
        Returns
        -------
        torch.Tensor, shape (batch, n_classes)
            Class logits for each sample in the batch.
        """
        B, C, T, BANDS = x.shape
        
        # Reshape to (batch, time, channels*bands) for Transformer
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * BANDS)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Global average pooling across time
        x = torch.mean(x, dim=1)
        
        # Classification
        return self.fc(x)


