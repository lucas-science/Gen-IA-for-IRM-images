"""Évaluation : reconstruction, démêlage, parcours latents.

"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def encode_dataset(
    model, loader, device: str = "cuda"
) -> tuple[np.ndarray, np.ndarray]:
    """Encode un split avec ``mu`` (sans sigma, déterministe).

    Returns:
        ``(mu, attrs)``, tableaux (N, D) et (N, K).
    """
    raise NotImplementedError


@torch.no_grad()
def reconstruction_metrics(model, loader, device: str = "cuda") -> dict[str, float]:
    """MSE et SSIM moyens entre coupes et reconstructions (``monai.metrics.SSIMMetric``).

    Returns:
        ``{"mse": ..., "ssim": ...}``.
    """
    raise NotImplementedError


def latent_attribute_correlation(z: np.ndarray, attrs: np.ndarray) -> np.ndarray:
    """Corrélation entre chaque dimension latente et chaque attribut.

    Quelle corrélation choisir, sachant que l'AR-VAE vise une relation monotone ?

    Returns:
        (D, K) matrice.
    """
    raise NotImplementedError


def dci(
    z_train: np.ndarray, a_train: np.ndarray, z_test: np.ndarray, a_test: np.ndarray
) -> dict:
    """Scores DCI (Eastwood & Williams 2018).

    Returns:
        Au moins ``{"disentanglement", "completeness", "informativeness", "importance"}``,
        ``importance`` étant la matrice (D, K).
    """
    raise NotImplementedError

