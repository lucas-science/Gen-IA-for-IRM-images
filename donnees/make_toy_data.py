"""Génère des données **jouet** au format du projet, pour tester le code sans les vraies IRM.

Chaque « cerveau » est une ellipse dont la taille dépend de la position de la
coupe, du sujet et de son sexe ; deux « ventricules » sombres grossissent avec
l'âge, l'un plus que l'autre selon le sujet ; un « thalamus » central rétrécit
quand on monte dans la pile (comme dans les vraies données, il suit le niveau de
coupe) et deux « noyaux caudés » sont plus grands au milieu de la pile. Les
attributs sont mesurés sur la carte des structures (``labels``), comme pour les
vraies données. Comme dans les vraies données, l'âge est
lié au « jeu de données » : le jeu A n'a que des jeunes, le jeu B que des âgés,
et leurs « scanners » ne donnent pas la même intensité. Ces
images n'ont rien de réaliste : elles servent à vérifier qu'un script tourne de
bout en bout en quelques minutes sur CPU, et à tester une perte AR sur un cas où
l'on connaît la réponse.

    python make_toy_data.py --out toy_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ATTR_NAMES = np.array(
    [
        "ratio_ventricules",
        "asymetrie_ventricules",
        "surface_cerveau",
        "niveau_coupe",
        "age",
        "sexe",
        "ratio_thalamus",
        "ratio_caude",
    ]
)
# Numéros SynthSeg utilisés par le jouet (mêmes numéros que les vraies cartes).
LABELS = {0: "fond", 2: "substance blanche cérébrale gauche", 4: "ventricule latéral gauche",
          10: "thalamus gauche", 11: "noyau caudé gauche", 43: "ventricule latéral droit"}
LEVEL_RANGE = (3.0, 25.0)  # niveau corrigé (mm) de la première et de la dernière coupe


def make_slice(
    rng: np.random.Generator, size: int, pos: float, head: float, age: float, sex: int, asym: float, tissue: float
):
    """Dessine une coupe jouet et mesure ses attributs.

    Args:
        rng: générateur aléatoire.
        size: côté de l'image.
        pos: position de la coupe dans [0, 1].
        head: facteur de taille du sujet (~1).
        age: âge en années.
        sex: 0 (F) ou 1 (H).
        asym: écart de taille entre les deux ventricules (0 = symétriques).
        tissue: intensité moyenne du tissu (dépend du « scanner »).

    Returns:
        ``(image, labels, attrs)`` : (size, size) float32 dans [0, 1], (size, size) uint8
        et (8,) float32.
    """
    yy, xx = np.mgrid[0:size, 0:size] / size - 0.5
    # La surface cérébrale est maximale au milieu de la pile de coupes.
    r = head * (0.30 + 0.12 * np.sin(np.pi * pos))
    # L'allongement de l'ellipse varie avec la position : sans cet indice, les coupes
    # pos et 1 - pos seraient identiques et la position ne serait pas identifiable.
    brain = (xx / ((0.65 + 0.3 * pos) * r)) ** 2 + (yy / r) ** 2 < 1
    # Ventricules : deux ellipses dont la taille croît avec l'âge et dépend de la position.
    v = (0.02 + 0.05 * (age - 20) / 70) * (0.5 + np.sin(np.pi * pos)) * head
    sides = []
    for cx, scale in ((-0.04, 1 + asym / 2), (0.04, 1 - asym / 2)):  # gauche, droite
        vs = v * scale
        sides.append(((xx - cx) / (0.6 * vs + 1e-3)) ** 2 + ((yy + 0.02) / (1.6 * vs + 1e-3)) ** 2 < 1)
    left, right = sides[0] & brain, sides[1] & brain
    vent = left | right
    # Thalamus : disque sous les ventricules, qui rétrécit puis disparaît en montant.
    rt = max(0.07 * head * (1 - 1.3 * pos), 0.0)
    thal = (xx**2 + (yy - 0.08) ** 2 < rt**2) & brain & ~vent
    # Noyaux caudés : petits disques contre les ventricules, plus grands au milieu de la pile.
    rc = 0.025 * head * (0.4 + np.sin(np.pi * pos))
    caud = (((np.abs(xx) - 0.07) ** 2 + (yy + 0.03) ** 2) < rc**2) & brain & ~vent & ~thal
    labels = np.where(brain, 2, 0).astype(np.uint8)
    labels[thal], labels[caud], labels[left], labels[right] = 10, 11, 4, 43
    img = np.where(brain, tissue + 0.08 * rng.standard_normal((size, size)), 0.0)
    img[thal | caud] = tissue - 0.12
    img[vent] = 0.1
    img = np.clip(img, 0, 1).astype(np.float32)
    nl, nr = left.sum(), right.sum()
    asym_measured = (nl - nr) / ((nl + nr) / 2) if nl + nr > 0 else 0.0
    nb = max(brain.sum(), 1)
    level = LEVEL_RANGE[0] + pos * (LEVEL_RANGE[1] - LEVEL_RANGE[0])
    attrs = np.array(
        [vent.sum() / nb, asym_measured, brain.sum(), level, age, sex, thal.sum() / nb, caud.sum() / nb],
        dtype=np.float32,
    )
    return img, labels, attrs


def make_split(rng: np.random.Generator, n_subjects: int, first_id: int, slices: int, size: int) -> dict:
    """Génère tous les sujets d'un split (le split est fait par sujet).

    Args:
        rng: générateur aléatoire.
        n_subjects: nombre de sujets.
        first_id: premier identifiant de sujet (pour qu'ils soient uniques entre splits).
        slices: nombre de coupes par sujet.
        size: côté des images.

    Returns:
        Dictionnaire au format des fichiers ``.npz`` du projet.
    """
    images, labels, attrs, subject, z_mni, cohort, scanner = [], [], [], [], [], [], []
    for s in range(n_subjects):
        sex = int(rng.integers(2))
        head, asym = rng.normal(1.0 + 0.05 * sex, 0.05), rng.normal(0.0, 0.2)
        old = s % 2  # jeu A (jeunes, scanner X) ou jeu B (âgés, scanner Y) : âge et scanner liés
        age = rng.uniform(55, 90) if old else rng.uniform(20, 40)
        for k in range(slices):
            img, lab, a = make_slice(rng, size, (k + 0.5) / slices, head, age, sex, asym, 0.60 if old else 0.52)
            images.append(img)
            labels.append(lab)
            attrs.append(a)
            subject.append(first_id + s)
            z_mni.append(int(round(a[3])))
            cohort.append("B" if old else "A")
            scanner.append("Y" if old else "X")
    return {
        "images": np.round(np.stack(images) * 255).astype(np.uint8),  # uint8 comme les vraies coupes
        "labels": np.stack(labels),
        "label_ids": np.array(sorted(LABELS), dtype=np.uint8),
        "label_names": np.array([LABELS[i] for i in sorted(LABELS)]),
        "attrs": np.stack(attrs),
        "attr_names": ATTR_NAMES,
        "subject": np.array(subject),
        "z_mni": np.array(z_mni, dtype=np.int16),
        "methode_niveau": np.array(["jouet"] * len(subject)),
        "cohorte": np.array(cohort),
        "scanner": np.array(scanner),
    }


def main() -> None:
    """Écrit ``train.npz``, ``val.npz`` et ``test.npz`` dans ``--out``."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="toy_data")
    p.add_argument("--size", type=int, default=128)  # 128 pour tester vite ; les vraies coupes font 256
    p.add_argument("--slices", type=int, default=20)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    first = 0
    for split, n in (("train", 40), ("val", 8), ("test", 8)):
        np.savez_compressed(out / f"{split}.npz", **make_split(rng, n, first, args.slices, args.size))
        first += n
        print(f"{split}: {n} sujets x {args.slices} coupes")


if __name__ == "__main__":
    main()
