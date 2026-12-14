# Calibration des VAE L1 et L2 sur les IRM T1

[Tableau et fichiers des dix modèles](models.md) · [Données complètes](comparison.csv) · [Écarts appariés](paired.csv) · [Protocole](../../../CALIBRATION.md)

Les dix modèles ont terminé 3 995 mises à jour chacun. Les temps de fit cumulés
représentent 31 min 35 s, validation et sauvegardes comprises. Le pic alloué
par PyTorch atteint 596 Mio, le pic réservé 680 Mio. Le choix repose uniquement
sur la validation à la cinquième époque, sur 1 644 coupes et 137 sujets.

## Deux critères de choix

**Fidélité cérébrale.** Le critère principal, SSIM cérébral moyen de la paire à β
partagé, choisit 10⁻⁵ (0,3312 contre 0,3087 à 10⁻⁴). L2 à 10⁻⁵ donne le meilleur
SSIM cérébral (0,3440), la MAE la plus faible (0,1686) et la MSE la plus faible
(0,0444). La KL atteint 63,65 nats par image et ρ médian vaut 0,029.
La qualité d'échantillonnage depuis le prior reste à mesurer.

**Compromis avec la régularisation.** Je retiendrais L2 à 10⁻⁴ pour une étude du
latent. La KL diminue de 74,7 % à 16,11 nats pour une baisse de 0,0270 du SSIM
cérébral. La MAE augmente de 0,0109 et la MSE de 0,0066. Les 32 dimensions
conservent chacune au moins 0,01 nat de KL. En remplaçant le code par celui
d'un autre sujet au même rang de coupe, le SSIM cérébral baisse de 0,0622 en
moyenne et 136 sujets sur 137 obtiennent un meilleur score avec leur propre code.
Cette recommandation donne du poids à la proximité du prior. Elle ne constitue
pas un optimum universel.

![Équilibre entre reconstruction et régularisation](balance.png)

## Sensibilité aux codes

| β | Baisse de SSIM si échange L1 | Baisse L2 | Dimensions avec KL < 0,01 nat L1 / L2 |
|---|---:|---:|---:|
| 10⁻⁵ | 0,08212 | 0,10279 | 0 / 0 |
| 10⁻⁴ | 0,05869 | 0,06215 | 0 / 0 |
| 10⁻³ | 0,01418 | 0,01697 | 16 / 23 |
| 10⁻² | 0,000014 | 0,000015 | 32 / 32 |
| 1 | −0,000003 | 0,000007 | 32 / 32 |

À 10⁻³, la sensibilité résiduelle aux codes suggère une utilisation partielle du
latent. À 10⁻² et 1, ρ médian dépasse 0,9997 et la KL totale reste sous 0,01 nat.
Ces deux observations et la quasi-absence d'effet de la permutation concordent
avec un effondrement quasi complet du posterior.

![Diagnostic latent par dimension](latent.png)

## Limites de la comparaison

L1 donne les meilleures MAE et MSE globales pour chaque β. L2 remporte les
trois métriques cérébrales pour chaque β. Le masque couvre environ 24 % de la
surface et les métriques globales accordent beaucoup de poids au fond. Le SSIM
cérébral exclut en outre les fenêtres chevauchant le bord du masque.

À 10⁻⁴, le gain de SSIM cérébral de L2 sur L1 est de 0,0164 (intervalle bootstrap
apparié à 95 % de 0,0144 à 0,0185). Cette incertitude porte sur les sujets à
modèles fixés. Une seule graine, cinq époques et une permutation ont été étudiées.
Certaines courbes, notamment L1 à 10⁻⁵, culminent avant la cinquième époque.
Les résultats ne démontrent ni convergence ni performance sur le test.

![Évolution sur cinq époques](trajectories.png)
