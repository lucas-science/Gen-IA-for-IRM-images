# Comparaison contrôlée VAE L1 / L2

Le dépôt initial contenait un squelette, sans architecture entraînable. Le VAE implémenté ici
respecte l'architecture MONAI prévue : `VarAutoEncoder` 2D, canaux 32/64/128/256,
strides 2/2/2/2, deux unités résiduelles par bloc, InstanceNorm, latent vectoriel de 32,
sortie sigmoid. Les deux expériences emploient exactement cette architecture.

## Environnement et commandes

Depuis la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-experiments.lock.txt
.venv/bin/python -m unittest discover -s tests -v
```

Les données réelles doivent être placées dans `donnees/data` (ou remplacer ce chemin ci-dessous).
Elles ne sont pas incluses dans ce checkout. Aucun split n'est recréé : train/val sont lus tels
quels et les identifiants sujets sont vérifiés disjoints, y compris avec test s'il existe.
Le test n'est jamais utilisé pour sélectionner ou comparer les modèles.

1. Vérifier CUDA et les batches **16 puis 32**, avec les deux pertes et chaque précision :

```bash
.venv/bin/python train_vae.py --mode probe --data donnees/data --out runs/probe_real --accelerator cuda --seed 42 --lr 0.0001 --beta 1 --latent-size 32
```

Chaque essai repart de zéro : trois batches d'entraînement et deux de validation au maximum.
`probe_results.json` rapporte succès/échec, durée et mémoire. Ce test inclut forward, backward,
Adam, métriques et vérification de finitude des gradients. Il ne prouve pas la stabilité sur
cinq époques. Il faut au moins 32 images dans chacun des deux splits.

2. Première paire recommandée après les essais synthétiques, cinq époques, batch 16 et BF16 si le test sur les splits originaux passe pour les deux pertes. Pour une référence FP32, remplacer `bf16-mixed` par `32-true` et choisir un autre dossier.

```bash
.venv/bin/python train_vae.py --mode compare --data donnees/data --out runs/l1_l2_5ep_bs16_bf16 --epochs 5 --accelerator cuda --batch-size 16 --precision bf16-mixed --seed 42 --lr 0.0001 --beta 1 --latent-size 32
```

3. Si BF16 et batch 32 passent **pour L1 et L2**, lancer une nouvelle paire avec ces réglages :

```bash
.venv/bin/python train_vae.py --mode compare --data donnees/data --out runs/l1_l2_5ep_bs32_bf16 --epochs 5 --accelerator cuda --batch-size 32 --precision bf16-mixed --seed 42 --lr 0.0001 --beta 1 --latent-size 32
```

Sinon conserver batch 16 ; utiliser `--precision 16-mixed` seulement si les essais FP16 passent,
ou `32-true` si les précisions mixtes échouent. Toujours appliquer le même réglage à L1 et L2.
Ne pas comparer L1 d'une paire avec L2 d'une autre. Les dossiers existants ne sont pas écrasés.
Au-delà de cinq époques, le script exige `--allow-long-run` : ne l'utiliser qu'après accord.

## Conditions communes et interprétation

- Graine 42 réinitialisée avant chaque modèle, poids initiaux identiques (SHA256 enregistré),
  DataLoader à générateur propre, aucun worker, augmentation ou redimensionnement.
- Adam : learning rate 1e-4, betas (0.9, 0.999), epsilon 1e-8, sans weight decay ni scheduler.
- Beta 1, reconstruction moyennée sur les pixels et le batch ; KL sommée sur les 32 dimensions
  latentes puis moyennée sur le batch. Ce choix de réduction est identique pour les deux pertes.
  Le KL peut dominer ; inspecter les courbes avant toute étude plus longue.
- Seule la reconstruction change : erreur absolue moyenne L1 ou erreur quadratique moyenne L2.
  La valeur numérique de `val_loss` L1 ne doit pas être comparée directement à celle de L2 :
  comparer MSE/MAE/SSIM communs. Les visualisations et métriques finales sont celles de la
  dernière époque pour les deux modèles ; `best` est sélectionné séparément par `val_loss`.
- Validation déterministe via décodage de `mu`. En train, échantillonnage du latent.
  Reconstruction et KL calculées en FP32 même sous autocast.
- Déterminisme strict, TF32 et cuDNN benchmark désactivés ; un opérateur non déterministe
  provoque une erreur. La reproductibilité bit à bit concerne un même matériel et environnement.

## Métriques et région cérébrale

MSE, MAE, SSIM sont calculées sur chaque coupe de validation puis moyennées avec le même poids
par coupe. Les pertes train et val (total/reconstruction/KL) sont pondérées par le nombre d'images,
y compris le dernier batch. Les métriques de validation couvrent tout le split dans `compare`.

Le masque vient des labels SynthSeg : `labels != 0` et `labels != 24` (exclusion du LCR
extracérébral ; ventricules conservés). Il est indépendant des reconstructions. Il s'agit d'une
région issue de la segmentation, pas d'un seuil d'intensité sur l'image reconstruite.
MSE/MAE cérébrales divisent l'erreur par le nombre de pixels du masque de chaque coupe.
SSIM : fenêtre gaussienne 11×11, sigma 1.5, data_range=1, K1=.01, K2=.03, sans padding.
Le SSIM cérébral retient uniquement les fenêtres entièrement incluses dans le masque ; les bords
anatomiques sont donc exclus. Une coupe avec masque vide ou sans fenêtre valide provoque une
erreur explicite plutôt qu'une métrique artificielle. Ne pas remplacer le fond par zéro pour
calculer le SSIM cérébral.

## Fichiers produits

Chaque paire a deux dossiers `l1/` et `l2/` contenant :

- `hyperparameters.json` : paramètres, architecture, SHA256 des splits et du code, poids initiaux,
  indices de validation, versions, GPU ; statistiques des attributs ajustées sur train seulement.
- `environment.txt` : versions exactes de toutes les dépendances (`pip freeze`).
- `history.csv`, `logs/`, `loss_curves.png` : train/val total, reconstruction et KL,
  métriques globales/cérébrales de validation par époque et durée par époque.
- `summary.json` : durée de `fit` (validation et écritures incluses, préparation exclue), pics
  CUDA alloués et réservés en octets, dernières métriques et chemins des checkpoints.
  Ces pics sont ceux du processus PyTorch, pas la consommation de tous les programmes du GPU.
- `checkpoints/` : meilleur modèle et dernier modèle, état optimiseur inclus.
- `reconstructions.png`, `reconstructions.npz` : mêmes indices val pour L1/L2, originaux,
  reconstructions finales, masques et sujets. Échelle fixe [0,1] pour toutes les figures.

`comparison.json` rassemble les résultats des deux pertes. Rechargement :

```python
from arvae_irm.comparison_module import ReconstructionVAE
model = ReconstructionVAE.load_from_checkpoint(
    'runs/l1_l2_5ep_bs16_bf16/l1/checkpoints/last.ckpt', map_location='cpu')
model.eval()
```

## Vérification sans données réelles

```bash
.venv/bin/python donnees/make_toy_data.py --out toy_data/probe256 --size 256 --slices 4
.venv/bin/python train_vae.py --mode probe --data toy_data/probe256 --out runs/probe_toy256 --accelerator cuda
```

Test de bout en bout CPU, limité à trois batches train et deux batches val par perte :

```bash
.venv/bin/python train_vae.py --mode smoke --data toy_data/probe256 --out runs/smoke_cpu256 --accelerator cpu
```

Les dossiers ci-dessus existent déjà après les vérifications de cette session ; pour répéter un
essai, utiliser un nouveau `--out` (par exemple `runs/probe_toy256_retry`).

### Vérifications du 14 décembre 2026

- Quatre tests automatisés réussis : calcul des pertes/gradients, métriques cérébrales,
  inférence déterministe, rejet de fuite de sujets entre splits.
- Deux tests CPU courts en 256×256 réussis : trois batches d'entraînement et deux de validation
  pour L1 et L2, avec figures, CSV et checkpoints dans `runs/smoke_cpu256/`.
- Identité des poids initiaux, splits, paramètres communs et indices visuels vérifiée entre
  L1 et L2. Les deux checkpoints rechargés reproduisent exactement les images sauvegardées.
- Après redémarrage, CUDA fonctionne sur la RTX 4060 Laptop. Le premier rapport
  `runs/probe_toy256/probe_results.json` correspond à la panne avant redémarrage.
- Aucun entraînement complet de cinq époques exécuté, aucun split réel créé. Le chargement
  des splits originaux est prévu depuis `donnees/data/` lorsqu'ils seront disponibles.

Ces données synthétiques servent à vérifier le fonctionnement et la mémoire à résolution 256².
Leurs scores ne mesurent pas la qualité de reconstruction d'IRM réelles.

### Mesures CUDA après redémarrage

Le test Lightning sur les images synthétiques de 256 × 256 a exécuté trois batches train
et jusqu'à deux batches val par essai réussi. Le tableau donne les pics PyTorch en Mio
pour ce test, identiques à l'arrondi pour L1 et L2. Voir `runs/probe_cuda256/probe_results.json`.

| Batch | Précision | Pic alloué | Pic réservé | L1 et L2 |
|---|---|---:|---:|---|
| 16 | FP32 | 934 | 1014 | succès |
| 16 | BF16 | 596 | 678 | succès |
| 32 | FP32 | 1702 | 2286 | succès |
| 32 | BF16 | 998 | 1108 | succès |

En FP16 standard, les gradients débordent dès le premier backward aux deux tailles.
Le contrôle complémentaire avec une échelle initiale de 128 réussit quatre pas Adam
pour chaque perte et chaque taille. Ce réglage reste limité au test complémentaire.

Le script local `runs/probe_cuda256/steps.py` enregistre dans `steps.json` les pertes,
la finitude des gradients et des poids et les temps CUDA. Débit indicatif en images/s
sur les trois derniers pas de quatre, hors chargement et validation, contrôles inclus.
Les pics alloués de ce test distinct incluent les tenseurs de diagnostic.

| Batch | Précision | Images/s L1 | Images/s L2 | Pic alloué max (Mio) |
|---|---|---:|---:|---:|
| 16 | FP32 | 227 | 230 | 1111 |
| 16 | FP16 échelle 128 | 449 | 453 | 758 |
| 16 | BF16 | 439 | 454 | 766 |
| 32 | FP32 | 216 | 216 | 1883 |
| 32 | FP16 échelle 128 | 470 | 425 | 1162 |
| 32 | BF16 | 438 | 439 | 1178 |

BF16 à 16 offre un débit proche de celui à 32 avec moins de mémoire. La KL domine
et fluctue fortement dès le deuxième pas dans toutes les précisions. Ces essais
vérifient le calcul sur quelques batches et ne permettent pas de conclure sur la convergence.

## Diagnostic de la KL avant les essais réels

Dans `arvae_irm/models.py`, `vae_loss` convertit les tenseurs en FP32 sous BF16.
Pour B images de P = 65 536 pixels dans [0,1], D = 32 et ℓ = log σ²,

- R₁ = Σᵢₚ |x̂ᵢₚ − xᵢₚ| / (BP), via `error.abs().mean()`.
- R₂ = Σᵢₚ (x̂ᵢₚ − xᵢₚ)² / (BP), via `error.square().mean()`.
- K = Σᵢⱼ (μᵢⱼ² + exp ℓᵢⱼ − 1 − ℓᵢⱼ) / (2B), via `.sum(1).mean()`.
- J = R + βK. Le masque cérébral sert uniquement à l'évaluation.

Avec le prior normal standard, K est en nats par image. Multiplier J par P donne
une reconstruction sommée par image + PβK. Le coefficient β = 1 correspond donc à
65 536 dans cette convention, ou à 32 si seule la KL passe à une moyenne par dimension.
Pour reproduire le rapport des coefficients de la somme des erreurs + K, β vaudrait
1/P ≈ 1,526 × 10⁻⁵ dans le code actuel. C'est un repère algébrique, sans hypothèse
sur la variance gaussienne ou l'échelle de Laplace. Aucun changement appliqué.

### Audit synthétique des checkpoints après trois mises à jour

| Objectif | R train | K train | K/R train | R val | K val | K/R val |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 0,36818 | 34,4946 | 93,69 | 0,35718 | 19,1186 | 53,53 |
| L2 | 0,17556 | 34,4917 | 196,46 | 0,16639 | 19,1147 | 114,88 |

Rapports des moyennes en BF16, batch 16. En FP32, K/R train vaut 93,56 et 196,18.
Au deuxième pas du contrôle séparé, K atteint environ 83,48 pour les deux pertes,
puis revient à 13,32 au troisième. Le train échantillonne z et la validation décode μ.

Pour reproduire l'audit sur les fichiers existants, choisir un dossier de sortie neuf.

```bash
.venv/bin/python diagnose_vae.py --probe runs/probe_cuda256 --data toy_data/probe256 --out runs/kl_audit_repeat
```

Le script compare les configurations (dont empreintes des poids et splits) et les originaux,
indices, sujets et masques sauvegardés. Il valide les checkpoints sans optimisation.
Sur trois batches train avec les poids fixés et un tirage apparié par batch, la médiane de
‖∇encodeur K‖₂ / ‖∇encodeur R‖₂ vaut 26 431 pour L1 et 42 895 pour L2, têtes μ et ℓ incluses.
Ces gradients bruts ne prédisent pas directement les mises à jour Adam.

Chaque validation d'au moins deux coupes écrit `posterior.csv` par époque et dimension
(indexée à partir de zéro). Le calcul en FP64 regroupe toutes les coupes évaluées avant
de calculer la variance de population et ρ = E[σ²] / (Var[μ] + E[σ²]).
Sur 32 coupes de 8 sujets, ρ médian vaut 0,726 dans les deux cas. Pour la dimension 8
en L1, ρ = 0,955 mais E[σ²] = 2,762 et K₈ = 0,714 nat. Une valeur élevée de ρ
peut coexister avec une variance qui dépend de l'entrée. Chercher sur plusieurs époques
ρ proche de 1, Kⱼ proche de zéro, μ proche de 0 et σ² proche de 1. Tester aussi
l'effet d'une permutation des codes entre images sur la qualité de reconstruction.

### Calibration proposée, non exécutée

1. Vérifier les empreintes des splits originaux. Réserver test à l'évaluation finale.
   Mesurer les deux gradients sur les mêmes batches train et les mêmes tirages à
   initialisation identique. Pour chaque objectif, calculer la médiane de ‖∇R‖₂/‖∇K‖₂.
2. Préparer une grille commune avec 1/P, la moyenne géométrique des deux médianes
   positives finies, cette moyenne divisée et multipliée par 10, et β = 1 comme témoin.
   Un équilibre des normes sert à centrer la recherche, sans imposer l'optimum.
3. Après accord, comparer les paires sur cinq époques, BF16, batch 16, graine 42,
   Adam 1e-4. Même ordre, initialisation, β constant et budget pour les deux objectifs.
   Suivre βK/R, gradients, Kⱼ et ρⱼ au cours du temps. Écarter les configurations
   instables ou présentant un collapse global persistant confirmé sur les deux diagnostics.
4. Fixer avant les essais le critère commun proposé, le meilleur SSIM cérébral moyen
   des deux modèles à l'époque 5, avec MAE puis MSE cérébrales pour départager.
   Publier les résultats de toute la grille, y compris les métriques globales, pour
   montrer la sensibilité à β. Verrouiller un seul β avant toute évaluation sur test.
   Une optimisation séparée de β répondrait à une autre question expérimentale.
