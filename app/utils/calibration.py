"""Calibration utilities for model confidence estimation."""

import numpy as np
from typing import Tuple, List, Optional
from sklearn.metrics import accuracy_score
import torch
import torch.nn.functional as F


class TemperatureScaling:
    """Temperature scaling for confidence calibration."""
    
    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature
        self.is_fitted = False
    
    def fit(self, logits: np.ndarray, labels: np.ndarray) -> None:
        """
        Fit temperature scaling on validation data.
        
        Args:
            logits: Raw model logits (N, num_classes)
            labels: True labels (N,)
        """
        logits_tensor = torch.tensor(logits, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        # Optimize temperature using cross-entropy loss
        temperature = torch.tensor(1.0, requires_grad=True)
        optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
        
        def eval_loss():
            optimizer.zero_grad()
            loss = F.cross_entropy(logits_tensor / temperature, labels_tensor)
            loss.backward()
            return loss
        
        optimizer.step(eval_loss)
        self.temperature = temperature.item()
        self.is_fitted = True
    
    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling and return calibrated probabilities."""
        if not self.is_fitted:
            # Use default temperature if not fitted
            pass
        
        logits_tensor = torch.tensor(logits, dtype=torch.float32)
        scaled_logits = logits_tensor / self.temperature
        probabilities = F.softmax(scaled_logits, dim=-1)
        return probabilities.numpy()
    
    def set_temperature(self, temperature: float) -> None:
        """Set temperature manually."""
        self.temperature = temperature
        self.is_fitted = True


def compute_ece(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10
) -> float:
    """
    Compute Expected Calibration Error (ECE).
    
    Args:
        probabilities: Predicted probabilities (N, num_classes)
        labels: True labels (N,)
        n_bins: Number of bins for calibration plot
    
    Returns:
        ECE value
    """
    if len(probabilities.shape) == 1:
        # Binary classification
        confidences = probabilities
    else:
        # Multi-class classification
        confidences = np.max(probabilities, axis=1)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracy_score(
                labels[in_bin],
                np.argmax(probabilities[in_bin], axis=1) if len(probabilities.shape) > 1 else (probabilities[in_bin] > 0.5).astype(int)
            )
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def compute_model_ece(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    n_bins: int = 10
) -> Tuple[float, np.ndarray]:
    """
    Compute ECE for a model with temperature scaling.
    
    Args:
        logits: Raw model logits
        labels: True labels
        temperature: Temperature for scaling
        n_bins: Number of bins for ECE computation
    
    Returns:
        Tuple of (ECE, calibrated_probabilities)
    """
    scaler = TemperatureScaling(temperature)
    calibrated_probs = scaler.predict_proba(logits)
    ece = compute_ece(calibrated_probs, labels, n_bins)
    
    return ece, calibrated_probs


def get_confidence_interval(
    probabilities: np.ndarray,
    confidence_level: float = 0.95
) -> Tuple[float, float]:
    """
    Compute confidence interval for predictions.
    
    Args:
        probabilities: Predicted probabilities
        confidence_level: Confidence level (e.g., 0.95 for 95%)
    
    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    if len(probabilities.shape) == 1:
        confidences = probabilities
    else:
        confidences = np.max(probabilities, axis=1)
    
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    lower_bound = np.percentile(confidences, lower_percentile)
    upper_bound = np.percentile(confidences, upper_percentile)
    
    return lower_bound, upper_bound
