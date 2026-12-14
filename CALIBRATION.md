# Calibration du VAE sur les coupes T1

## Exécution et reprise

Depuis la racine du dépôt, dans l'environnement CUDA existant, la première commande
entraîne puis vérifie la paire à β = 0,0001. La deuxième reprend la grille restante.
Relancer la deuxième commande après une interruption.

```bash
.venv/bin/python calibrate.py --first-only
.venv/bin/python calibrate.py
.venv/bin/python check_codes.py
.venv/bin/python report_grid.py
```

Le lanceur vérifie les empreintes des fichiers train et val de Maël. Le split test
reste fermé. Les dix modèles repartent de la même initialisation et utilisent des
générateurs dédiés aux chargeurs, tous initialisés avec la graine 42. Chaque
époque couvre 12 780 images en 799 batches, dont un dernier de 12 images.
La validation déterministe utilise μ sur les 1 644 coupes des 137 sujets.

La grille gère ses fichiers sous `runs/calibration/<beta>/<l1 ou l2>/`.
Le fichier `completed.txt` désigne la tentative validée. Un verrou exclut deux
lanceurs simultanés. Les tentatives précédentes sont conservées. Pour un modèle
incomplet, une nouvelle tentative restaure le dernier checkpoint de fin d'époque
avant l'époque 5, Adam, le générateur du chargeur, l'état aléatoire CUDA et les
diagnostics. Si seule la finalisation a échoué, elle rejoue la dernière époque.
Une interruption avant le premier checkpoint demande de reprendre le modèle
à son initialisation. La reprise suppose le même code et le même environnement.
Pour une grille indépendante, utiliser `--out runs/autre_grille` pour calibrate.py,
puis `--root runs/autre_grille` pour les deux scripts d'analyse.

## Conventions

MONAI VarAutoEncoder, latent vectoriel 32, batch 16, BF16 mixed, Adam à 0,0001,
graine 42, cinq époques. Aucune augmentation. Les réductions sont en FP32.
La reconstruction R est la MAE ou la MSE moyennée sur les 65 536 pixels et le
batch. K est la KL sommée sur les 32 coordonnées puis moyennée sur le batch.
La perte vaut R + βK. En multipliant tout l'objectif par 65 536, on obtient
une somme des erreurs par image, moyennée sur le batch, avec β_somme = 65 536 β.
Cette équivalence des poids relatifs suppose une somme sans facteur 1/2.

| β code | β somme |
|---:|---:|
| 0,00001 | 0,65536 |
| 0,0001 | 6,5536 |
| 0,001 | 65,536 |
| 0,01 | 655,36 |
| 1 | 65 536 |

## Lecture des résultats

- `epochs.csv` conserve les pertes train et val, la KL brute et pondérée,
  les métriques et les pics CUDA cumulés. `loss_curves.png` trace les quatre termes.
  `summary.json` mesure la durée murale de fit incluant validation et écritures.
  Le rapport distingue ce temps de la somme des durées des époques validées.
- `posterior.csv` donne les 32 KL et ρ par époque, avec ρ = E[σ²] / (Var[μ] + E[σ²]).
  L'indicateur KL < 0,01 nat est descriptif. Une valeur élevée de ρ seule
  ne permet pas de diagnostiquer un effondrement.
- Chaque checkpoint correspond à une fin d'époque, de epoch-00 à epoch-04.
  `last.ckpt` sert aux comparaisons. Les images PNG et NPZ sont reconstruites
  avec μ en FP32 après fit. Les mesures de validation proviennent du passage BF16.
- Le diagnostic complémentaire décale les codes μ de 68 sujets en conservant
  le rang de coupe. Une baisse du SSIM cérébral indique que le décodeur utilise
  des informations spécifiques à l'image. Une seule permutation est testée.
- `report/paired.csv` donne les différences L2 moins L1 à β fixé et les
  percentiles 2,5 et 97,5 de 10 000 rééchantillonnages appariés par sujet.
  Ces intervalles décrivent la variabilité sur la validation à modèles fixés.
  Ils ne capturent ni la variabilité entre graines ni l'effet de la sélection.
- La comparaison principale utilise l'époque 5, le SSIM cérébral moyen des
  deux pertes à β partagé, puis les erreurs cérébrales et les diagnostics latents.
  Les scores globaux peuvent être favorisés par le fond noir.
