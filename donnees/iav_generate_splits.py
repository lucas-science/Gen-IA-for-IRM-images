from pathlib import Path
import numpy as np

PAR_COUPE = ("images", "labels", "attrs", "subject", "z_mni",
             "cohorte", "scanner", "methode_niveau")       # une valeur par coupe

with np.load("coupes.npz") as f:
    d = {k: f[k] for k in f.files}

rng = np.random.default_rng(0)                     # changez la graine pour un autre découpage
ensemble_du_sujet = {}
for jeu in np.unique(d["cohorte"]):                # même proportion de chaque jeu partout
    sujets = np.unique(d["subject"][d["cohorte"] == jeu])
    rng.shuffle(sujets)
    n = round(0.1 * len(sujets))
    for i, s in enumerate(sujets):
        ensemble_du_sujet[s] = "test" if i < n else "val" if i < 2 * n else "train"
ensemble = np.array([ensemble_du_sujet[s] for s in d["subject"]])

Path("data").mkdir(exist_ok=True)
for nom in ("train", "val", "test"):
    m = ensemble == nom
    sous = {k: v[m] if k in PAR_COUPE else v for k, v in d.items()}
    np.savez_compressed(f"data/{nom}.npz", **sous)
    print(nom, m.sum(), "coupes,", len(np.unique(d["subject"][m])), "sujets")