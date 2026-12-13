"""Modules Lightning : la boucle d'entraînement, sans boucle à écrire. 

Docs : https://lightning.ai/docs/pytorch/stable/common/lightning_module.html

- appelez ``self.save_hyperparameters()`` dans ``__init__`` : le checkpoint se recharge alors avec
  ``LitVAE.load_from_checkpoint(path)`` sans rien d'autre ;
- passez-y aussi ``attr_names`` et les statistiques du scaler (moyenne, écart-type) ;
- loggez chaque terme de perte séparément avec ``self.log`` (recon, kl, perc, adv, ar...) avec au choix tensorboard ou weightsandbiases.

Avec un discriminateur, il y a deux optimiseurs : ``self.automatic_optimization = False`` et
les pas à la main (``self.optimizers()``, ``self.manual_backward``). Docs :
https://lightning.ai/docs/pytorch/stable/model/manual_optimization.html
"""

from __future__ import annotations

import lightning as L


class LitVAE(L.LightningModule):
    """VAE, beta-VAE ou AR-VAE selon ``beta`` et ``gamma`` ; pertes perceptuelle et adversariale en option.

    Args:
        latent_size: dimension du latent.
        image_size: hauteur et largeur des coupes (carrées).
        beta: poids du KL.
        gamma: poids du terme AR (0 : pas d'AR).
        delta: raideur du tanh du terme AR.
        perceptual_weight: poids de la perte perceptuelle (0 : désactivée ; à tester, ex. 1e-3).
        adv_weight: poids de la perte adversariale (0 : désactivée ; à tester, ex. 1e-2).
        warmup_epochs: époques sans terme adversarial.
        lr, lr_disc: pas d'apprentissage du VAE et du discriminateur.
        attr_names: noms des attributs, dans l'ordre des dimensions latentes.
        attr_mean, attr_std: statistiques du scaler, pour revenir en unités physiques.
    """

    def __init__(
        self,
        latent_size=32,
        image_size=256,
        beta=1.0,
        gamma=0.0,
        delta=10.0,
        perceptual_weight=0.0,
        adv_weight=0.0,
        warmup_epochs=10,
        lr=1e-4,
        lr_disc=5e-4,
        attr_names=None,
        attr_mean=None,
        attr_std=None,
    ):
        super().__init__()
        raise NotImplementedError

    def training_step(self, batch, batch_idx):
        raise NotImplementedError

    def validation_step(self, batch, batch_idx):
        """Évaluez avec ``mu`` (pas de tirage) : MSE, SSIM, et pourquoi pas une mesure de démêlage."""
        raise NotImplementedError

    def configure_optimizers(self):
        raise NotImplementedError


class LitPseudoOracle(L.LightningModule):
    """Entraînement du pseudo-oracle.

    Args:
        n_attrs: nombre d'attributs.
        lr: pas d'apprentissage.
        attr_names, attr_mean, attr_std: comme pour :class:`LitVAE`.
    """

    def __init__(
        self, n_attrs=8, lr=1e-3, attr_names=None, attr_mean=None, attr_std=None
    ):
        super().__init__()
        raise NotImplementedError

    def training_step(self, batch, batch_idx):
        raise NotImplementedError

    def validation_step(self, batch, batch_idx):
        """Erreur absolue moyenne **par attribut**, pas seulement la moyenne."""
        raise NotImplementedError

    def configure_optimizers(self):
        raise NotImplementedError
