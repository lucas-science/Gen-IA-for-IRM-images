"""Entraîne un VAE, un beta-VAE ou un AR-VAE.

Exemple d'utilisation :
    python train_vae.py --data toy_data --out runs/test --epochs 2 --accelerator cpu   # test rapide
    python train_vae.py --data ../donnees/data --out runs/arvae_g1 --gamma 1.0

Étapes :
    1. lire les arguments, fixer la graine (``L.seed_everything``) ;
    2. construire le ``SliceDataModule`` et le ``LitVAE`` (avec ``attr_names`` et le scaler) ;
    3. ``L.Trainer`` avec un logger (``CSVLogger`` ou ``TensorBoardLogger``), un ``ModelCheckpoint``
       sur une métrique de validation, ``default_root_dir=--out`` ;
    4. ``trainer.fit(...)``, puis enregistrer quelques reconstructions en PNG.

Avant un run long : ``Trainer(fast_dev_run=True)``, puis ``Trainer(overfit_batches=1)``
(la perte doit tendre vers ~0 sur un seul batch, sinon il y a un bug).
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
