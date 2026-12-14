# Squelette du projet — AR-VAE + pseudo-oracle sur IRM T1

La comparaison reproductible **VAE L1 / L2** est maintenant implémentée dans
`train_vae.py` : voir [EXPERIMENTS.md](EXPERIMENTS.md) pour les commandes CUDA,
les essais de batch 16/32, la mixed precision et les métriques cérébrales.
Les modules AR-VAE et pseudo-oracle ci-dessous restent des squelettes.

Ce dossier fournit :

- une **structure** : des fichiers avec les fonctions attendues, leurs signatures et une docstring,
  sans code ;
- Des bonnes pratiques de code + continuité avec ce qui est déjà fait dans le projet (ci-dessous) : c'est ce qui permettra de réutiliser votre code dans
  la thèse qui suit le projet ;
- un générateur de **données jouet** pour tout tester sur CPU en quelques minutes.

Architectures, pertes, régularisations, organisation du code : c'est à vous.
Vous pouvez renommer, découper, ajouter des fichiers.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # ou conda / uv
pip install -r requirements.txt
nbdime config-git --enable                            # diffs de notebooks lisibles (une fois par clone)
python make_toy_data.py --out toy_data                # données jouet, quelques secondes
```

Les vraies données sont dans `../donnees/data/` (`train.npz`, `val.npz`, `test.npz`), décrites dans
`../donnees/README.md`. Exemple : `python train_vae.py --data ../donnees/data --out runs/vae`.

## Structure proposée

| Fichier | Contenu |
|---|---|
| `arvae_irm/data.py` | lecture des `.npz`, standardisation des attributs, `Dataset`, `LightningDataModule` |
| `arvae_irm/models.py` | `VAE`, `vae_loss`, `ar_regularization`, `PseudoOracle` (PyTorch pur) |
| `arvae_irm/lit_modules.py` | `LitVAE`, `LitPseudoOracle` : pas, pertes, journalisation |
| `arvae_irm/metrics.py` | MSE/SSIM, corrélations latent/attribut, DCI, parcours latents |
| `arvae_irm/viz.py` | figures |
| `train_vae.py`, `train_pseudo_oracle.py` | scripts en ligne de commande |
| `notebooks/01_prise_en_main.ipynb` | questions pour explorer les données |

## Intégration

1. **Données** : lire les `.npz` tels quels. Images ramenées dans [0, 1]. Attributs **standardisés
   avec les statistiques du train**, et ces statistiques enregistrées avec chaque modèle.
2. **Ordre** : l'attribut `k` (ordre de `attr_names`) est porté par la dimension latente `k` ;
   les dimensions au-delà de 6 sont libres.
3. **Pseudo-oracle** : `oracle(x) -> (B, 6)`, attributs standardisés.
4. **Checkpoints** : modules Lightning avec `self.save_hyperparameters()`, rechargeables par
   `LitVAE.load_from_checkpoint(path)` ; ils contiennent `attr_names` et les statistiques du scaler.

## Bonnes pratiques

- **Lightning** sépare le modèle (`nn.Module`), la logique d'entraînement (`LightningModule`), les
  données (`LightningDataModule`) et la boucle (`Trainer`). Gardez les réseaux en PyTorch pur dans
  `models.py` : ils restent réutilisables sans Lightning.
- **Testez petit avant de lancer long** : données jouet, `Trainer(fast_dev_run=True)`, puis
  `Trainer(overfit_batches=1)`. Si la perte ne descend pas presque à zéro sur un batch, il y a un bug.
- **Loggez chaque terme de perte séparément** (recon, KL, AR) : c'est comme ça qu'on voit
  un posterior collapse ou un terme qui écrase les autres.
- **Graine fixée** (`L.seed_everything`) et **comparaisons à conditions égales** (même latent, mêmes
  époques, même graine), sinon une différence ne prouve rien.
- **Git** dès le premier jour, une branche par personne, des commits courts.
- Ne mélangez jamais les splits : le découpage est fait **par sujet** (ou par jeu de données mais des coupes d'un même sujet ne doivent pas se retrouver à la fois dans le train et le test).

## Workflow Git

`main` est protégée : personne ne pousse directement dessus. Chacun travaille sur sa branche
(`lucas`, `fadwa`, `jinane`) et passe par une Pull Request, qui doit être approuvée par **au moins
une autre personne** avant d'être mergée. Un nouveau commit après approbation annule l'approbation.

**1. Première fois : récupérer sa branche**

```bash
git clone https://github.com/lucas-science/Gen-IA-for-IRM-images.git
cd Gen-IA-for-IRM-images
git switch <prenom>
```

**2. Travailler sur sa branche**

```bash
git add <fichiers>
git commit -m "feat: ajout du dataloader IRM"
git push
```

**3. Ouvrir une PR vers `main`**

```bash
gh pr create --base main --head <prenom> --title "Dataloader IRM" --body "Ce que fait la PR"
```

Ou via le bouton **Compare & pull request** sur GitHub. Ajouter un ou deux reviewers.

**4. Relecture**

Le reviewer lit l'onglet *Files changed*, puis **Review changes** → **Approve** ou
**Request changes**. Les corrections se font par de nouveaux commits sur la même branche (la PR se
met à jour toute seule). Une fois approuvée : **Merge**.

Les notebooks sont illisibles sur GitHub (JSON brut). Pour les relire en local, venv activé :

```bash
gh pr checkout <numero>
git diff main...HEAD -- notebooks/                    # diff cellule par cellule
nbdiff-web main HEAD -- notebooks/<fichier>.ipynb     # vue navigateur avec les figures
```

**5. Continuer sur sa branche après un merge**

```bash
git switch <prenom>
git fetch origin
git merge origin/main
git push
```

**Bonnes pratiques**

- `git fetch && git merge origin/main` régulièrement, pas seulement après un merge : moins de conflits.
- Des PR petites et fréquentes, plus rapides à relire.
- En cas de conflit : corriger les fichiers marqués, `git add`, puis `git commit`.

## Ressources

- Lightning : [LightningModule](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html),
  [DataModule](https://lightning.ai/docs/pytorch/stable/data/datamodule.html),
  [débogage](https://lightning.ai/docs/pytorch/stable/debug/debugging_basic.html).
- MONAI, tutoriels :
  [VAE à latent vectoriel sur MedNIST](https://github.com/Project-MONAI/tutorials/blob/main/modules/varautoencoder_mednist.ipynb)
  (le modèle du projet),
  [MONAI + Lightning](https://github.com/Project-MONAI/tutorials/blob/main/modules/TorchIO_MONAI_PyTorch_Lightning.ipynb).
- MONAI, briques utiles : `nets.VarAutoEncoder` (le VAE du projet), `losses.PerceptualLoss`,
  `nets.PatchDiscriminator`, `losses.PatchAdversarialLoss`, `nets.Regressor`, `metrics.SSIMMetric`.
- Pertes perceptuelle et adversariale : pas imposées. La base est reconstruction + KL (+ AR), comme dans
  les articles ; testez-les ensuite et gardez-les si elles améliorent les résultats.
  Recette MONAI avec warm-up :
  [LDM 2D](https://github.com/Project-MONAI/tutorials/tree/main/generation/2d_ldm) (partie autoencodeur).
- Lightning, [optimisation manuelle](https://lightning.ai/docs/pytorch/stable/model/manual_optimization.html)
  (deux optimiseurs : VAE et discriminateur).
- La présentation du projet (`../presentation/pres.pdf`) : pièges et métriques.

## Format des données

| Clé | Forme | Contenu |
|---|---|---|
| `images` | (N, 256, 256) | coupes T1, uint8 |
| `labels` | (N, 256, 256) | structure SynthSeg de chaque pixel, uint8 (`label_ids`, `label_names`) |
| `attrs` | (N, 8) | attributs en unités physiques |
| `attr_names` | (8,) | `ratio_ventricules`, `asymetrie_ventricules`, `surface_cerveau`, `niveau_coupe`, `age`, `sexe`, `ratio_thalamus`, `ratio_caude` |
| `subject` | (N,) | identifiant anonyme du sujet |
| `z_mni` | (N,) | hauteur de la coupe dans le repère MNI (mm) |
| `methode_niveau` | (N,) | repères utilisés pour `niveau_coupe` |
| `cohorte` | (N,) | jeu de données d'origine (`PAN`, `LEMON`, `NIMH`, `GRAND`, `BONN`) |
| `scanner` | (N,) | constructeur et modèle du scanner |

`asymetrie_ventricules` = (gauche − droite) / moyenne des deux côtés ; `sexe` vaut 0 (F) ou 1 (H).
Dans les données jouet, l'âge est lié au jeu de données et au scanner, comme dans les vraies.
