# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Audit de comparabilité des familles de mesures, par parlement.

Sorties :
- outputs/audit.csv          (contrat) famille, source, part_zeros, moyenne, ecart_type, langue_de_calcul
- outputs/audit_colonnes.csv (détail par colonne, hors contrat)

moyenne / ecart_type sont exprimés en unités d'écart-type global des 4 parlements
étiquetés (moyenne ~0 et écart-type ~1 = distribution comparable).

Lancer depuis la racine : python -m compare.audit [--max-rows 100000]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
DATA = Path("data")
OUT = Path("outputs")
FICHIERS = {
    "train": DATA / "x_train_final.csv",
    "test": DATA / "x_test_final.csv",
    "italia": DATA / "x_Italia.csv",
}
CIBLES = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
META = {"id", "clean_text", "date", "source"}
PREFIXES = ["nrc_", "glove_mean_", "native_", "en_", "ctx_"]  # le reste = famille A
FAMILLES_TRADUCTION = {"nrc_", "glove_mean_", "en_", "ctx_"}   # B, D, G, H
SOURCES_TRADUITES = {"assemblee", "senat", "italia"}
SOURCES_ETIQUETEES = {"assemblee", "senat", "uk_commons", "us_congress"}
ATTENDU = {"A_surface": 29, "nrc_": 32, "glove_mean_": 50, "native_": 37, "en_": 38, "ctx_": 28}


def famille(col: str) -> str:
    """Renvoie la famille d'une colonne d'après son préfixe (A_surface par défaut, cible pour les y)."""
    if col in CIBLES:
        return "cible"
    for p in PREFIXES:
        if col.startswith(p):
            return p
    return "A_surface"


def langue_de_calcul(fam: str, source: str) -> str:
    """Indique si la famille est calculée sur le texte d'origine ou sur une traduction anglaise."""
    if fam in FAMILLES_TRADUCTION and source in SOURCES_TRADUITES:
        return "traduction"
    return "origine"


def lire_entete(path: Path) -> list[str]:
    """Renvoie la liste des colonnes d'un CSV sans charger les données."""
    return list(pd.read_csv(path, nrows=0).columns)


def accumuler(path: Path, toutes_cols: list[str], acc: dict, chunksize: int, max_rows: int | None) -> None:
    """Lit un CSV par morceaux et cumule, par source et par colonne : effectif, zéros, somme, somme des carrés."""
    entete = lire_entete(path)
    cols = [c for c in entete if c not in META]
    usecols = cols + (["source"] if "source" in entete else [])
    lus = 0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        if "source" in chunk.columns:
            sources = chunk["source"].astype(str)
        else:
            sources = pd.Series("italia", index=chunk.index)
        X = chunk[cols].apply(pd.to_numeric, errors="coerce").astype("float32").reindex(columns=toutes_cols)
        for source, bloc in X.groupby(sources):
            v = bloc.to_numpy(dtype=np.float64)
            a = acc.setdefault(source, {k: np.zeros(len(toutes_cols)) for k in ("n", "nz", "s", "ss")})
            a["n"] += (~np.isnan(v)).sum(axis=0)
            a["nz"] += (v == 0).sum(axis=0)
            a["s"] += np.nansum(v, axis=0)
            a["ss"] += np.nansum(v * v, axis=0)
        lus += len(chunk)
        print(f"  {path.name} : {lus:,} lignes", end="\r")
        if max_rows and lus >= max_rows:
            break
    print()


def tableau_colonnes(acc: dict, toutes_cols: list[str]) -> pd.DataFrame:
    """Calcule les statistiques par colonne et par source, brutes puis en unités globales (4 parlements étiquetés)."""
    blocs = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for source, a in acc.items():
            n = a["n"]
            moy = a["s"] / n
            blocs.append(pd.DataFrame({
                "colonne": toutes_cols, "source": source, "n": n,
                "part_zeros": a["nz"] / n,
                "moyenne_brute": moy,
                "ecart_type_brut": np.sqrt(np.clip(a["ss"] / n - moy**2, 0, None)),
            }))
        refs = [s for s in acc if s in SOURCES_ETIQUETEES]
        n_g = sum(acc[s]["n"] for s in refs)
        mu_g = sum(acc[s]["s"] for s in refs) / n_g
        sd_g = np.sqrt(np.clip(sum(acc[s]["ss"] for s in refs) / n_g - mu_g**2, 0, None))
    det = pd.concat(blocs, ignore_index=True)
    det = det.merge(pd.DataFrame({"colonne": toutes_cols, "mu_g": mu_g, "sd_g": sd_g}), on="colonne")
    sd = det["sd_g"].replace(0, np.nan)
    det["moyenne_z"] = (det["moyenne_brute"] - det["mu_g"]) / sd
    det["ecart_type_z"] = det["ecart_type_brut"] / sd
    det["famille"] = det["colonne"].map(famille)
    return det


def tableau_familles(det: pd.DataFrame) -> pd.DataFrame:
    """Agrège par famille et par source au format du contrat audit.csv (sans les cibles)."""
    present = det[(det["n"] > 0) & (det["famille"] != "cible")]
    audit = present.groupby(["famille", "source"], as_index=False).agg(
        part_zeros=("part_zeros", "mean"),
        moyenne=("moyenne_z", "mean"),
        ecart_type=("ecart_type_z", "mean"),
    )
    audit["langue_de_calcul"] = [langue_de_calcul(f, s) for f, s in zip(audit["famille"], audit["source"])]
    return audit[["famille", "source", "part_zeros", "moyenne", "ecart_type", "langue_de_calcul"]].round(3)


def main() -> None:
    """Lance l'audit sur train, test et Italie, puis écrit les deux fichiers de sortie."""
    p = argparse.ArgumentParser()
    p.add_argument("--max-rows", type=int, default=None, help="test rapide : lignes max par fichier")
    p.add_argument("--chunksize", type=int, default=100_000)
    args = p.parse_args()

    toutes_cols: list[str] = []
    for nom, path in FICHIERS.items():
        cols = [c for c in lire_entete(path) if c not in META]
        manquantes = [c for c in toutes_cols if c not in cols]
        if toutes_cols and manquantes:
            print(f"[!] {nom} : {len(manquantes)} colonnes absentes, ex. {manquantes[:5]}")
        toutes_cols += [c for c in cols if c not in toutes_cols]

    compte = pd.Series([famille(c) for c in toutes_cols]).value_counts()
    print("Colonnes par famille (attendu entre parenthèses) :")
    for fam, n in compte.items():
        print(f"  {fam:12s} {n:4d} ({ATTENDU.get(fam, '-')})")

    acc: dict = {}
    for nom, path in FICHIERS.items():
        accumuler(path, toutes_cols, acc, args.chunksize, args.max_rows)

    det = tableau_colonnes(acc, toutes_cols)
    audit = tableau_familles(det)
    OUT.mkdir(exist_ok=True)
    det.round(4).to_csv(OUT / "audit_colonnes.csv", index=False)
    audit.to_csv(OUT / "audit.csv", index=False)

    for col in ("part_zeros", "moyenne", "ecart_type"):
        print(f"\n{col} (famille × source) :")
        print(audit.pivot(index="famille", columns="source", values=col).to_string())


if __name__ == "__main__":
    main()
