# Données du projet IAV « AR-VAE » — coupes T1 de sujets sains

Coupes axiales **T1** de sujets sains, 256 × 256 pixels de 1 mm, avec la carte des structures
(SynthSeg) de chaque coupe et huit attributs. Les nombres de sujets et de coupes par jeu et par
ensemble sont dans `manifest.csv` (une ligne par coupe).

## Contenu

```
data/train.npz, data/val.npz, data/test.npz
manifest.csv     une ligne par coupe : ensemble, indice dans le .npz, sujet, jeu, scanner, z_mni,
                 méthode du niveau, les huit attributs
apercu.png       neuf coupes d'entraînement tirées au hasard
SHA256SUMS       sommes de contrôle (sha256sum -c SHA256SUMS)
```

Clés de chaque `.npz` :

| Clé | Forme | Contenu |
|---|---|---|
| `images` | (N, 256, 256) uint8 | coupe T1, 0–255 (divisez par 255) |
| `labels` | (N, 256, 256) uint8 | numéro de structure SynthSeg de chaque pixel (0 = fond) |
| `label_ids`, `label_names` | (33,) | numéros et noms des structures |
| `attrs` | (N, 8) float32 | attributs, unités physiques, dans l'ordre de `attr_names` |
| `attr_names` | (8,) | noms des attributs |
| `subject` | (N,) | numéro de sujet anonyme |
| `z_mni` | (N,) | hauteur de la coupe dans le repère MNI (mm) |
| `cohorte`, `scanner` | (N,) | jeu de données d'origine, constructeur et modèle du scanner |
| `methode_niveau` | (N,) | repères utilisés pour `niveau_coupe` (voir plus bas) |

## Attributs

| Attribut | Définition |
|---|---|
| `ratio_ventricules` | surface des ventricules latéraux / surface du cerveau dans la coupe |
| `asymetrie_ventricules` | (gauche − droite) / moyenne des deux côtés ; 0 = symétriques (et 0 si aucun ventricule) |
| `surface_cerveau` | surface du cerveau dans la coupe, mm² (liquide autour du cerveau exclu) |
| `niveau_coupe` | niveau anatomique de la coupe, en mm (voir plus bas) |
| `age` | âge du sujet le jour de l'IRM, en années |
| `sexe` | 0 = femme, 1 = homme |
| `ratio_thalamus` | surface des thalamus / surface du cerveau dans la coupe (0 si absent) |
| `ratio_caude` | surface des noyaux caudés / surface du cerveau dans la coupe (0 si absent) |

Les surfaces viennent de `labels`, mesurées sur la coupe elle-même.

**Attention, `ratio_thalamus` suit de près `niveau_coupe`** (corrélation de Spearman −0,88) : dans la
plage de coupes, le thalamus rétrécit puis disparaît quand on monte (il est absent de 22 % des
coupes). C'est volontaire : deux attributs presque redondants sont le cas le plus difficile à
séparer dans le latent. Regardez ce qu'en fait l'AR-VAE. L'âge et le sexe viennent des
métadonnées des jeux.

## Préparation des images

1. T1 de la même séance que la FLAIR du sujet, correction du biais (N4).
2. Recalage **rigide** (rotation et translation, aucune déformation) de la T1 sur la FLAIR du sujet,
   elle-même alignée rigidement sur le cerveau de référence MNI-ICBM2009c, puis **un seul**
   rééchantillonnage sur une grille de 256 × 256 × 256 voxels de 1 mm. La taille d'un cerveau dans
   l'image est sa taille réelle.
3. Masque du cerveau (celui de la FLAIR), intensités ramenées dans [0, 1] une fois par volume
   (percentiles 0,5 et 99,5 dans le cerveau).
4. Structures : SynthSeg sur la T1 native (tête entière), étiquettes portées sur la grille par le
   même recalage.

## Le niveau de coupe

Deux cerveaux alignés rigidement n'ont pas leurs structures à la même hauteur (taille de la tête,
forme). On corrige la hauteur avec trois repères du sujet, pris sur sa propre segmentation : le bas
du cervelet, le centre des thalamus et le haut de la cavité intracrânienne. Chaque repère est envoyé
sur sa valeur médiane dans une population de 2260 sujets (−51,8 ; 8,5 ; 70,2 mm), et la hauteur est
interpolée linéairement entre deux repères. Cette correction réduit d'environ 40 % l'écart entre
sujets de la position de repères indépendants (plancher et toit des ventricules, noyau caudé,
putamen, hippocampe, 4e ventricule). `methode_niveau` vaut `cb_th_icv` dans ce cas ; pour GRAND,
dont les T1 sont distribuées sans crâne, le bas du lobe temporal et le haut du cerveau remplacent le
cervelet et la cavité intracrânienne (`tl_th_brain`).

Les coupes gardées sont, pour chaque sujet, celles dont le niveau est le plus proche d'une suite de
niveaux espacés de 2 mm, dans la plage où au moins 90 % des sujets ont plus de 100 mm² de
ventricules latéraux dans la coupe.

## Règles

- Les ensembles sont séparés **par sujet** : ne mélangez jamais les fichiers.
- Standardisez les attributs avec les statistiques de `train` seulement.
- Âge, sexe et scanner sont liés au jeu de données : évaluez aussi à l'intérieur d'un jeu.
- Données de volontaires : même publiques, elles ne servent qu'au projet et ne se partagent pas.

## Licences et citations

Les cinq jeux sont sous licence CC0 sur OpenNeuro. Citez-les dans le rapport :

| Jeu | Identifiant | À citer |
|---|---|---|
| PAN | OpenNeuro ds007522 | le jeu et le « PAN Writing Block » (liste dans le README du jeu) |
| LEMON | OpenNeuro ds000221 | Babayan *et al.*, *Scientific Data* 6:180308, 2019 |
| NIMH | OpenNeuro ds005752 | Nugent *et al.*, *Scientific Data* 9:518, 2022 |
| Bonn | OpenNeuro ds004199 | le DOI du jeu (témoins sains seulement) |
| GRAND | OpenNeuro ds007831 | le DOI du jeu |

Prétraitement et segmentations : travail de thèse, laboratoire CREATIS (INSA Lyon). Une phrase de
remerciement suffit.
