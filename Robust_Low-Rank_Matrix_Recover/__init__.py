"""
Robust Matrix Completion based on Factorization and Truncated-Quadratic Loss Function

This package implements two algorithms:
- HOAT: Half-Quadratic Additive Truncated form
- HOMT: Half-Quadratic Multiplicative Truncated form
"""

__version__ = "1.0.0"

from lp_f import lp_f
from hoat import hoat
from homt import homt
from utils import (
    add_mixed_noise,
    add_salt_pepper_noise,
    calculate_psnr,
    calculate_ssim,
    load_image,
    generate_observation_mask,
    visualize_results,
    save_metrics_to_csv,
    Timer
)

__all__ = [
    'lp_f',
    'hoat',
    'homt',
    'add_mixed_noise',
    'add_salt_pepper_noise',
    'calculate_psnr',
    'calculate_ssim',
    'load_image',
    'generate_observation_mask',
    'visualize_results',
    'save_metrics_to_csv',
    'Timer'
]