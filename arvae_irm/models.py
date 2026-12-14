"""Réseaux et pertes : VAE, terme AR, pseudo-oracle.

Modèle imposé : ``monai.networks.nets.VarAutoEncoder``, à latent **vectoriel** (B, D), comme dans
l'AR-VAE et ses applications médicales (l'AR-VAE associe une dimension à un attribut ;
Tutoriel : https://github.com/Project-MONAI/tutorials/blob/main/modules/varautoencoder_mednist.ipynb

Pertes de netteté, fournies par MONAI :
``monai.losses.PerceptualLoss``, ``monai.networks.nets.PatchDiscriminator``,
``monai.losses.PatchAdversarialLoss``. Recette et warm-up :
https://github.com/Project-MONAI/tutorials/tree/main/generation/2d_ldm

Pour le pseudo-oracle : ``monai.networks.nets.Regressor`` est un point de départ.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class VAE(nn.Module):
    """Enveloppe de ``VarAutoEncoder``

    Interface attendue (voir le contrat dans le ``README.md``) :
    ``encode(x) -> (mu, logvar)``, ``decode(z) -> x_hat``, ``forward(x) -> (x_hat, mu, logvar, z)``.

    Args:
        latent_size: dimension D du latent (au moins le nombre d'attributs).
        image_size: côté des coupes carrées (256 pour le projet, plus petit pour tester vite).
    """

    def __init__(self, latent_size: int = 32, image_size: int = 256):
        super().__init__()
        from monai.networks.nets import VarAutoEncoder
        self.net = VarAutoEncoder(
            spatial_dims=2, in_shape=(1, image_size, image_size), out_channels=1,
            latent_size=latent_size, channels=(32, 64, 128, 256), strides=(2, 2, 2, 2),
            num_res_units=2, norm="INSTANCE", use_sigmoid=True,
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 1, H, W) dans [0, 1] -> ``(mu, logvar)``, deux tenseurs (B, D)."""
        return self.net.encode_forward(x)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """z = mu + sigma * epsilon, (B, D)."""
        return mu.float() + torch.exp(0.5 * logvar.float()) * torch.randn_like(mu.float())

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(B, D) -> (B, 1, H, W) dans [0, 1]."""
        return self.net.decode_forward(z)

    def forward(self, x: torch.Tensor):
        """Renvoie ``(x_hat, mu, logvar, z)``."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode(z), mu, logvar, z


def vae_loss(x_hat, x, mu, logvar, beta: float = 1.0, reconstruction: str = "l1"):
    """Reconstruction + beta * KL.

    Choisissez la réduction (somme ou moyenne sur les pixels) en connaissance de cause : elle
    fixe le poids réel du KL. Voir la présentation, « posterior collapse ».

    Returns:
        ``(total, recon, kl)``, trois scalaires (à journaliser séparément).
    """
    if reconstruction not in {"l1", "l2"}:
        raise ValueError(reconstruction)
    error = x_hat.float() - x.float()
    recon = error.abs().mean() if reconstruction == "l1" else error.square().mean()
    mu, logvar = mu.float(), logvar.float()
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
    return recon + beta * kl, recon, kl


def ar_regularization(
    z: torch.Tensor, attrs: torch.Tensor, delta: float = 10.0
) -> torch.Tensor:
    """Terme de régularisation de l'AR-VAE (Pati & Lerch 2021, éq. 7-8).

    Convention : l'attribut ``k`` (colonne ``k`` de ``attrs``) est associé à ``z[:, k]``.

    Args:
        z: (B, D) latents, D >= K.
        attrs: (B, K) attributs standardisés.
        delta: raideur du tanh.

    Returns:
        Scalaire, ajouté à la perte du VAE avec un poids ``gamma``.
    """
    raise NotImplementedError


class PseudoOracle(nn.Module):
    """Régresseur : coupe (B, 1, H, W) -> attributs standardisés (B, K).

    Il jugera des images générées, plus floues que les vraies : pensez-y dès l'entraînement.

    Args:
        n_attrs: nombre d'attributs prédits.
    """

    def __init__(self, n_attrs: int = 8):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
