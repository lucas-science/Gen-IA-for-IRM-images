"""Chargement des coupes et de leurs attributs

Format des fichiers : voir le ``README.md`` (un ``.npz`` par split).

Points à ne pas rater :
- le découpage est fait **par sujet** : ne mélangez jamais les coupes entre splits ;
- standardisez les attributs avec les statistiques du **train** seulement ;
- gardez ``cohorte`` et ``scanner`` à portée de main : il en faudra pour vérifier les biais
  du pseudo-oracle (évaluation à l'intérieur d'un même jeu de données).
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import numpy as np
from torch.utils.data import DataLoader, Dataset


def load_split(root: str | Path, split: str) -> dict[str, np.ndarray]:
    """Charge ``<root>/<split>.npz``.

    Args:
        root: dossier contenant ``train.npz``, ``val.npz``, ``test.npz``.
        split: ``"train"``, ``"val"`` ou ``"test"``.

    Returns:
        Dictionnaire de tableaux numpy, images en float32 dans [0, 1].
    """
    raise NotImplementedError


class AttributeScaler:
    """Standardise les attributs (moyenne 0, écart-type 1) avec les statistiques du train.

    Ses statistiques doivent être enregistrées avec le modèle : sans elles, impossible de
    revenir en unités physiques (ml, années...) pour les figures.

    Args:
        attrs_train: (N, K) attributs bruts du split d'entraînement.
    """

    def __init__(self, attrs_train: np.ndarray):
        raise NotImplementedError

    def transform(self, attrs: np.ndarray) -> np.ndarray:
        """Unités physiques (N, K) -> attributs standardisés (N, K)."""
        raise NotImplementedError

    def inverse(self, attrs: np.ndarray) -> np.ndarray:
        """Attributs standardisés (N, K) -> unités physiques (N, K)."""
        raise NotImplementedError


class SliceDataset(Dataset):
    """Une coupe et ses attributs.

    ``dataset[i]`` renvoie un dictionnaire, au moins ``{"image": (1, H, W) float32,
    "attrs": (K,) float32 standardisés}``. Ajoutez ce dont vous aurez besoin (sujet, cohorte...).

    Args:
        data: dictionnaire renvoyé par :func:`load_split`.
        scaler: :class:`AttributeScaler` ajusté sur le train.
    """

    def __init__(self, data: dict[str, np.ndarray], scaler: AttributeScaler):
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> dict:
        raise NotImplementedError


class SliceDataModule(L.LightningDataModule):
    """Les trois splits pour Lightning.

    Docs : https://lightning.ai/docs/pytorch/stable/data/datamodule.html

    Args:
        root: dossier des ``.npz``.
        batch_size: taille de batch. La perte AR compare les coupes d'un même batch :
            évitez les batchs trop petits (et pensez à ``drop_last`` pour le train).
        num_workers: processus de chargement.
    """

    def __init__(self, root: str | Path, batch_size: int = 64, num_workers: int = 2):
        super().__init__()
        raise NotImplementedError

    def setup(self, stage: str | None = None) -> None:
        """Charge les splits, ajuste le scaler sur le train, construit les datasets."""
        raise NotImplementedError

    def train_dataloader(self) -> DataLoader:
        raise NotImplementedError

    def val_dataloader(self) -> DataLoader:
        raise NotImplementedError

    def test_dataloader(self) -> DataLoader:
        raise NotImplementedError
