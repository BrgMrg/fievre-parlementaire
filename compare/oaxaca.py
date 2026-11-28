# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Décomposition d'Oaxaca-Blinder (version poolée de Neumark) des écarts d'émotion entre parlements.

Défi NON supervisé : pas d'étiquettes. La cible y est un PROXY :
  --y nrc     : nrc_V_mean (valence) et nrc_A_mean (arousal), lexique NRC [défaut, disponible tout de suite]
  --y scores  : valence_hat / arousal_hat de outputs/scores.parquet (Ayoub), dès qu'il existe
Attention : pour assemblee, senat et italia, NRC est calculé sur une traduction anglaise (voir audit.csv).

X = composition, uniquement NON émotionnelle : thème dominant, log_n_words, structure
(question_present, numeric_token_fraction, mean_words_per_sentence), mois, année.

composition = (X̄_A − X̄_B)·β*   (β* : régression poolée de y sur X + indicatrice de groupe)
style       = écart − composition
IC 95 % du style : bootstrap par grappes de séances (source + date).

Sorties : outputs/decomposition.csv (contrat), outputs/decomposition_detail.csv (part en %, IC de la composition).
Échantillon mis en cache : data/cache/echantillon_compare.parquet (jamais commité).

Lancement depuis la racine :
  python -m compare.oaxaca --temoins          # Assemblée/Sénat et Communes/Congrès seulement
  python -m compare.oaxaca                    # toutes les paires
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare.themes import AUCUN, charger_dictionnaire, theme_dominant

SEED = 2026
DATA = Path("data")
CACHE = DATA / "cache" / "echantillon_compare.parquet"
OUT = Path("outputs")

N_PAR_SOURCE = 50_000
N_BOOT = 200
LONGUEUR = ["log_n_words"]
STRUCTURE = ["question_present", "numeric_token_fraction", "mean_words_per_sentence"]
PROXY = {"valence": "nrc_V_mean", "arousal": "nrc_A_mean"}
COLONNES = ["id", "clean_text", "date", "source"] + LONGUEUR + STRUCTURE + list(PROXY.values())

PAIRES_TEMOINS = [("assemblee", "senat"), ("uk_commons", "us_congress")]
PAIRES_MIXTES = [("uk_commons", "assemblee"), ("us_congress", "assemblee"),
                 ("uk_commons", "senat"), ("us_congress", "senat")]
PAIRES_ITALIE = [("assemblee", "italia"), ("uk_commons", "italia"),
                 ("senat", "italia"), ("us_congress", "italia")]


def construire_echantillon(force: bool = False) -> pd.DataFrame:
    """Tire ~N_PAR_SOURCE discours par source (train pour les 4 parlements, x_Italia pour l'Italie), tague le thème, met en cache."""
    if CACHE.exists() and not force:
        return pd.read_parquet(CACHE)
    rng = np.random.default_rng(SEED)
    dico = charger_dictionnaire()
    morceaux = []
    for fichier, total_par_source in [("x_train_final.csv", 217_474), ("x_Italia.csv", 438_394)]:
        p = min(1.0, N_PAR_SOURCE / total_par_source)
        entete = pd.read_csv(DATA / fichier, nrows=0).columns
        cols = [c for c in COLONNES if c in entete]
        for i, ch in enumerate(pd.read_csv(DATA / fichier, usecols=cols, chunksize=100_000, low_memory=False)):
            if "source" not in ch.columns:
                ch["source"] = "italia"
            if "id" not in ch.columns:
                ch["id"] = ["it_" + str(k) for k in ch.index]
            ch = ch[rng.random(len(ch)) < p].copy()
            ch["theme"] = theme_dominant(ch["clean_text"].astype(str).str.slice(0, 6000), ch["source"], dico).values
            morceaux.append(ch.drop(columns="clean_text"))  # on ne garde pas les textes : mémoire bornée
            print(f"  {fichier} : morceau {i + 1}", flush=True)
    df = pd.concat(morceaux, ignore_index=True)
    df["id"] = df["id"].astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in LONGUEUR + STRUCTURE + list(PROXY.values()):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE, index=False)
    return df


def ajouter_cibles(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, list[str]]:
    """Ajoute les cibles y (brutes et z-scorées sur l'ensemble de l'échantillon) selon le proxy choisi."""
    if mode == "scores":
        sc = pd.read_parquet(OUT / "scores.parquet", columns=["id", "valence_hat", "arousal_hat"])
        sc["id"] = sc["id"].astype(str)
        df = df.drop(columns=[c for c in ["valence_hat", "arousal_hat"] if c in df]).merge(sc, on="id", how="inner")
        src = {"valence": "valence_hat", "arousal": "arousal_hat"}
    else:
        src = PROXY
    cibles = []
    for nom, col in src.items():
        y = df[col].astype("float64")
        df[f"{nom}_brut"] = y
        df[f"{nom}_z"] = (y - y.mean()) / y.std()
        cibles += [f"{nom}_z", f"{nom}_brut"]
    return df, cibles


def matrice_X(d: pd.DataFrame) -> tuple[np.ndarray, dict[str, list[int]], list[str]]:
    """Construit X (non émotionnel) et les indices des groupes de variables pour le détail."""
    themes = sorted(t for t in d["theme"].unique() if t != AUCUN)
    blocs, groupes, noms = [], {}, []

    def ajouter(groupe, mat, libelles):
        """Ajoute un bloc de colonnes et mémorise leurs indices."""
        debut = len(noms)
        blocs.append(mat)
        noms.extend(libelles)
        groupes.setdefault(groupe, []).extend(range(debut, len(noms)))

    ajouter("themes", np.column_stack([(d["theme"] == t).to_numpy(float) for t in themes]) if themes
            else np.zeros((len(d), 0)), [f"theme={t}" for t in themes])
    ajouter("longueur", d[LONGUEUR].to_numpy(float), LONGUEUR)
    ajouter("structure", d[STRUCTURE].to_numpy(float), STRUCTURE)
    mois = d["date"].dt.month.fillna(1).astype(int)
    ajouter("temps", np.column_stack([(mois == m).to_numpy(float) for m in range(2, 13)]
                                     + [d["date"].dt.year.fillna(d["date"].dt.year.median()).to_numpy(float)]),
            [f"mois={m}" for m in range(2, 13)] + ["annee"])
    X = np.column_stack(blocs)
    if np.isnan(X).any():  # imputation par la moyenne de colonne (rare : quelques NaN de structure)
        moy = np.nanmean(X, axis=0)
        r, c = np.where(np.isnan(X))
        X[r, c] = moy[c]
    return X, groupes, noms


def decomposer(X, y, g, w, groupes) -> dict:
    """Neumark pondéré : régression poolée de y sur [1, X, g], puis composition = (X̄_A − X̄_B)·β*."""
    Z = np.column_stack([np.ones(len(y)), X, g])
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(Z * sw[:, None], y * sw, rcond=None)[0]
    b = beta[1:-1]
    a, bb = g == 1, g == 0
    xa = np.average(X[a], axis=0, weights=w[a])
    xb = np.average(X[bb], axis=0, weights=w[bb])
    ecart = np.average(y[a], weights=w[a]) - np.average(y[bb], weights=w[bb])
    contrib = (xa - xb) * b
    res = {"ecart": ecart, "composition": contrib.sum()}
    res["style"] = ecart - res["composition"]
    for nom, idx in groupes.items():
        res[f"detail_{nom}"] = contrib[idx].sum()
    return res


def poids_bootstrap(grappes: np.ndarray, g: np.ndarray, rng) -> np.ndarray:
    """Tire des grappes (séances) avec remise dans chaque parlement et renvoie un poids par ligne."""
    w = np.zeros(len(grappes))
    for val in (0, 1):
        m = g == val
        codes, inv = np.unique(grappes[m], return_inverse=True)
        tirage = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)))
        w[m] = tirage[inv]
    return w


def une_paire(df: pd.DataFrame, a: str, b: str, cible: str, rng) -> dict:
    """Décompose l'écart A − B pour une cible, avec IC bootstrap 95 % par grappes de séances."""
    d = df[df["source"].isin([a, b])].dropna(subset=[cible]).reset_index(drop=True)
    X, groupes, _ = matrice_X(d)
    y = d[cible].to_numpy(float)
    g = (d["source"] == a).to_numpy(int)
    # map(str) : « NaT » pour une date manquante, en pandas 2 comme 3 (astype(str) y laisse NaN en pandas 3)
    grappes = (d["source"].map(str) + "|" + d["date"].map(str)).to_numpy()
    res = decomposer(X, y, g, np.ones(len(y)), groupes)
    boot = [decomposer(X, y, g, poids_bootstrap(grappes, g, rng), groupes) for _ in range(N_BOOT)]
    st = np.array([r["style"] for r in boot])
    co = np.array([r["composition"] for r in boot])
    res.update(a=a, b=b, cible=cible, n=len(d),
               ic_bas=np.percentile(st, 2.5), ic_haut=np.percentile(st, 97.5),
               composition_ic_bas=np.percentile(co, 2.5), composition_ic_haut=np.percentile(co, 97.5))
    res["part_composition_pct"] = 100 * res["composition"] / res["ecart"] if abs(res["ecart"]) > 1e-9 else np.nan
    return res


def main() -> None:
    """Point d'entrée : échantillon, cibles, décomposition de chaque paire, écriture des sorties."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--y", choices=["nrc", "scores"], default="nrc")
    ap.add_argument("--temoins", action="store_true", help="seulement les paires de même langue")
    ap.add_argument("--refaire-echantillon", action="store_true")
    ap.add_argument("--paire", default=None, help="une seule paire, ex. assemblee,senat (résultat ajouté aux sorties)")
    args = ap.parse_args()

    df = construire_echantillon(args.refaire_echantillon)
    print(df.groupby("source").size().to_string())
    print("Part de discours sans thème :", df.groupby("source")["theme"].apply(lambda s: round((s == AUCUN).mean(), 3)).to_dict())
    df, cibles = ajouter_cibles(df, args.y)

    paires = PAIRES_TEMOINS + ([] if args.temoins else PAIRES_MIXTES + PAIRES_ITALIE)
    if args.paire:
        paires = [tuple(args.paire.split(","))]
    rng = np.random.default_rng(SEED)
    lignes = []
    for a, b in paires:
        for c in cibles:
            r = une_paire(df, a, b, c, rng)
            lignes.append(r)
            print(f"{a:>11} − {b:<11} {c:<12} écart={r['ecart']:+.3f} compo={r['composition']:+.3f} "
                  f"style={r['style']:+.3f} [{r['ic_bas']:+.3f}; {r['ic_haut']:+.3f}] "
                  f"part compo={r['part_composition_pct']:.0f}%", flush=True)

    res = pd.DataFrame(lignes)
    res["cible"] = res["cible"] + ("_proxy_nrc" if args.y == "nrc" else "_scores")
    OUT.mkdir(exist_ok=True)
    contrat = ["a", "b", "cible", "ecart", "composition", "style", "detail_themes", "detail_longueur",
               "detail_structure", "ic_bas", "ic_haut"]
    contrat_df = res[contrat].round(3)
    if args.paire and (OUT / "decomposition_detail.csv").exists():  # mode paire : on remplace cette paire, on garde les autres
        autre = lambda t: t[~((t["a"] == paires[0][0]) & (t["b"] == paires[0][1]))]
        res = pd.concat([autre(pd.read_csv(OUT / "decomposition_detail.csv")), res], ignore_index=True)
        if (OUT / "decomposition.csv").exists():  # lignes existantes recopiées telles quelles (pas de double arrondi)
            contrat_df = pd.concat([autre(pd.read_csv(OUT / "decomposition.csv")), contrat_df], ignore_index=True)
    contrat_df.to_csv(OUT / "decomposition.csv", index=False)
    res.round(4).to_csv(OUT / "decomposition_detail.csv", index=False)
    print("Écrit : outputs/decomposition.csv et outputs/decomposition_detail.csv")


if __name__ == "__main__":
    main()
