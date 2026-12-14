# Deux VAE L2 après 30 époques

**Choix pour la génération et le latent : β = 10⁻⁴, époque 30.** Il réduit la KL brute de 78 % par rapport à β = 10⁻⁵ à l'époque 30, avec une baisse du SSIM cérébral de 0,0276. Les tirages du prior ont moins d'artefacts périphériques. **Pour reconstruire des coupes observées, β = 10⁻⁵ à l'époque 28** atteint le meilleur SSIM cérébral de validation.

| β | Meilleur SSIM | Checkpoint sélectionné | Dernier | Diagnostics |
|---|---:|---|---|---|
| 10⁻⁵ | 0,4202 | [Époque 28](../1e-5/attempt-1797272089719024463/checkpoints/best.ckpt) | [Époque 30](../1e-5/attempt-1797272089719024463/checkpoints/last.ckpt) | [Dimensions](../1e-5/attempt-1797272089719024463/posterior.csv) |
| 10⁻⁴ | 0,3913 | [Époque 30](../1e-4/attempt-1797273088147976135/checkpoints/best.ckpt) | [Époque 30](../1e-4/attempt-1797273088147976135/checkpoints/last.ckpt) | [Dimensions](../1e-4/attempt-1797273088147976135/posterior.csv) |

## Convergence

Les moyennes des époques 21–25 et 26–30 permettent de voir la tendance malgré les fluctuations.

| β | Perte train | Perte validation | SSIM cérébral | MAE cérébrale |
|---|---|---|---|---|
| 10⁻⁵ | 0,00681 → 0,00631 | 0,00769 → 0,00746 | 0,4109 → 0,4184 | 0,1141 → 0,1103 |
| 10⁻⁴ | 0,00979 → 0,00936 | 0,00923 → 0,00888 | 0,3775 → 0,3891 | 0,1201 → 0,1168 |

Les gains ralentissent. À 10⁻⁵, l'écart de perte train–validation augmente et le SSIM plafonne sur les dernières époques. Il n'y a pas de dégradation durable en validation. À 10⁻⁴, le meilleur score arrive à la dernière époque. La convergence complète reste incertaine. Le train échantillonne le latent alors que la validation décode μ. Les pertes totales incluent des poids de KL différents, ce qui limite leur comparaison directe.

![Courbes](curves.png)

## Reconstruction et dépendance au latent

À l'époque 30, le gain de SSIM cérébral de 10⁻⁵ sur 10⁻⁴ vaut 0,0276, intervalle bootstrap apparié à 95 % [0,0254 ; 0,0296] sur 137 sujets, 10 000 tirages à modèles fixés. Une seule graine a été étudiée. L'avantage en MAE est de 0,0055. Les contours et les ventricules sont visibles, mais les détails corticaux sont lissés, surtout à 10⁻⁴.

![Détail](detail.png)

[Reconstructions complètes](comparison_recon.png) · [Erreurs absolues à 30, échelle 0–0,4](errors.png)

Le décalage des codes de 68 sujets à rang de coupe constant réduit le SSIM cérébral de 0,1614 et 0,1179 respectivement. Les 137 sujets bénéficient de leur propre code dans les deux cas. Aucun effondrement global observé. À 10⁻⁴, dix dimensions ont ρ > 0,95 à l'époque 30 (indices 8, 14, 15, 19, 20, 21, 22, 23, 24, 25). Leur KL varie de 0,0108 à 0,0350 nat. Elles semblent peu informatives. À 10⁻⁵, le ρ maximal est de 0,0323 et la KL minimale par dimension de 1,80 nat.

![Latent](latent.png)

## Prior et interpolations

Pour chaque checkpoint, les mêmes 128 codes N(0,I) sont décodés en FP32, graine 42. Les planches présentent les huit premiers sans sélection. Sur les pixels toujours noirs en validation (67,1 % du champ), l'intensité moyenne générée à l'époque 30 vaut 0,0400 pour 10⁻⁵ contre 0,0020 pour 10⁻⁴. La part de ces pixels dépassant 0,5 est de 3,49 % contre 0 % sur ces tirages. Ce contrôle mesure les artefacts périphériques et ne valide pas l'anatomie. Les images à 10⁻⁴ sont plus homogènes. L'écart-type intertirages moyen par pixel est de 0,0378 contre 0,1653 à 10⁻⁵, où les artefacts augmentent aussi la dispersion.

![Prior](comparison_prior.png)

L'interpolation linéaire entre μ des coupes 141 et 1146 de validation utilise sept coefficients de 0 à 1. Les originaux encadrent les décodages. Les contours et la taille des ventricules évoluent progressivement sur cet exemple. Une paire ne permet pas de conclure à un contrôle anatomique ou à un démêlage du latent.

![Interpolation](comparison_interp.png)

## Traçabilité

Reprise des checkpoints de calibration à l'époque 5, Adam et états aléatoires inclus. Après un SIGTERM à l'époque 7 du modèle 10⁻⁴, reprise depuis sa dernière époque complète. À 8 puis 30 époques, les états du chargeur et de CUDA concordent entre modèles. Les deux historiques comptent 30 époques et 23 970 mises à jour. Sélection sur les 1 644 coupes de validation uniquement. Le split test n'a pas été ouvert.

[Historique](history.csv) · [Étapes clés](summary.csv) · [Prior](prior.csv) · [Permutation et intervalles](ablation.json)

Depuis la racine du dépôt, le lanceur ignore les modèles terminés. Les scripts suivants reproduisent les figures et diagnostics dans ce dossier.

```bash
.venv/bin/python continue_l2.py
.venv/bin/python inspect_l2.py
.venv/bin/python followup_metrics.py
.venv/bin/python l2_ablation.py
```
