# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Ajoute l'Italie à outputs/profils.csv et outputs/invariance.csv, sans toucher aux autres parlements.

Les profils et l'invariance publiés (v0.3.1) ont été calculés en mode --sample, sur sample_x_test.csv
(~2 500 discours par parlement, sans l'Italie). Pour rester comparable, l'Italie est calculée ici sur un
échantillon aléatoire de même taille tiré dans x_Italia.csv — le même que celui de measure.validate
(même graine), si bien que profils, invariance et ICC portent sur les mêmes discours.
Les marqueurs étant normalisés par rangs au sein de chaque langue, les valeurs fr/en ne changent pas.

Lancement depuis la racine : python -m measure.completer_italie
"""
from pathlib import Path

import numpy as np
import pandas as pd

from measure.codebook import MARQUEURS, SEED
from measure.invariance import compute_native_composites, safe_corr
from measure.score_unsupervised import load_split_texts, score_language_subset
from measure.validate import echantillon_italie

DATA, OUT = Path("data"), Path("outputs")


def main() -> None:
    """Calcule les marqueurs italiens sur l'échantillon, puis met à jour profils.csv et invariance.csv."""
    echantillon = load_split_texts(DATA / "sample_x_test.csv")
    n = max(1, len(echantillon) // max(1, echantillon["source"].nunique()))
    it = echantillon_italie(DATA / "x_Italia.csv", n=n, rng=np.random.default_rng(SEED + 1))
    if it is None:
        raise FileNotFoundError("data/x_Italia.csv introuvable.")

    marq = score_language_subset(it, "it")

    # Profils : moyenne de chaque marqueur, même format que measure.export_profils
    prof = pd.read_csv(OUT / "profils.csv")
    prof = prof[prof["source"] != "italia"]
    ajout = pd.DataFrame([{"source": "italia", "marqueur": m, "valeur": round(float(marq[m].mean()), 3)}
                          for m in MARQUEURS if m in marq.columns])
    pd.concat([prof, ajout], ignore_index=True).to_csv(OUT / "profils.csv", index=False)
    print(f"profils.csv : {len(ajout)} lignes italiennes")

    # Invariance : mêmes paires que measure.invariance, scores NRC fournis dans x_Italia.csv
    nrc = []
    debut = 0
    for ch in pd.read_csv(DATA / "x_Italia.csv", usecols=["nrc_V_mean", "nrc_A_mean"], chunksize=200_000):
        ch.insert(0, "id", [f"italia_{i}" for i in range(debut, debut + len(ch))])
        debut += len(ch)
        nrc.append(ch[ch["id"].isin(set(marq["id"]))])
    g = compute_native_composites(marq).merge(pd.concat(nrc), on="id", how="inner")
    paires = [("natif_valence", "nrc_V_mean"), ("natif_arousal", "nrc_A_mean")]
    paires += [(m, t) for m in MARQUEURS if m in g.columns for t in ("nrc_V_mean", "nrc_A_mean")]
    lignes = []
    for nat, trad in paires:
        x, y = g[nat].to_numpy(np.float32), g[trad].to_numpy(np.float32)
        r, rho = safe_corr(x, y, "pearson"), safe_corr(x, y, "spearman")
        lignes.append({"source": "italia", "n_discours": len(g), "mesure_native": nat, "mesure_traduite": trad,
                       "pearson_r": round(r, 4) if np.isfinite(r) else np.nan,
                       "spearman_rho": round(rho, 4) if np.isfinite(rho) else np.nan})
    inv = pd.read_csv(OUT / "invariance.csv")
    inv = inv[inv["source"] != "italia"]
    pd.concat([inv, pd.DataFrame(lignes)], ignore_index=True).to_csv(OUT / "invariance.csv", index=False)
    print(f"invariance.csv : {len(lignes)} lignes italiennes (n = {len(g)} discours)")
    print(pd.DataFrame(lignes).head(2).to_string(index=False))


if __name__ == "__main__":
    main()
