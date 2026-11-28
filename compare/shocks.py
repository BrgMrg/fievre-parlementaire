# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Chocs communs (COVID, Lehman) : fièvre, demi-vie, cliquet, contagion hors sujet, placebo, BH.

Défi non supervisé : y = proxy NRC (nrc_A_mean pour l'arousal, nrc_V_mean pour la valence), z-scoré.

Fièvre = y − ŷ(thème, mois, longueur), ŷ ajusté par OLS sur les semaines AVANT le choc (par source et par choc).
y_k = fièvre hebdomadaire à k semaines du choc − moyenne des 26 semaines précédentes.
Demi-vie : y_k = c + A·φ^k sur k = 0..26 → t½ = ln 2 / (−ln φ), cliquet = c ; IC par bootstrap des semaines.
Effet = moyenne(y_k, k = 0..12) ; test de Welch semaines après / avant ; Benjamini-Hochberg sur tous les tests.
Contagion = effet hors thème du choc / effet dans le thème du choc.
Placebo = même calcul avec une date fictive 52 semaines plus tôt.

Sorties :
  outputs/chocs.csv          (contrat, cible = arousal) choc, source, t_demi, t_demi_ic, cliquet, contagion, q
  outputs/chocs_detail.csv   (valence et arousal, effets, p, placebo, paramètres)
  outputs/chocs_reponses.csv (choc, source, cible, k, y) pour les courbes du site
Cache : data/cache/chocs/serie_<fichier>.parquet

Lancement depuis la racine (chaque étape reprend là où la précédente s'est arrêtée) :
  python -m compare.shocks --construire x_train_final.csv
  python -m compare.shocks --construire x_test_final.csv
  python -m compare.shocks --construire x_Italia.csv
  python -m compare.shocks --analyser
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from statsmodels.stats.multitest import multipletests

from compare.themes import charger_dictionnaire, theme_dominant

SEED = 2026
DATA = Path("data")
CACHE = DATA / "cache" / "chocs"
OUT = Path("outputs")

CHOCS = {
    "covid": {
        "dates": {"italia": "2020-03-09", "us_congress": "2020-03-13", "assemblee": "2020-03-17", "senat": "2020-03-17"},
        "themes": ["Santé & crise sanitaire"],
    },
    "lehman": {
        "dates": {s: "2008-09-15" for s in ["assemblee", "senat", "uk_commons", "us_congress", "italia"]},
        "themes": ["Économie & emploi", "Finances publiques"],
    },
}
AVANT, APRES = 104, 52        # fenêtre lue, en semaines
K_POST, K_EFFET, K_BASE = 26, 12, 26
PLACEBO = 52
N_BOOT = 200
PROXY = {"arousal": "nrc_A_mean", "valence": "nrc_V_mean"}
COLS = ["id", "clean_text", "date", "source", "log_n_words"] + list(PROXY.values())


def dans_une_fenetre(dates: pd.Series, sources: pd.Series) -> pd.Series:
    """Vrai si le discours tombe dans la fenêtre [choc − AVANT sem., choc + APRES sem.] d'un choc de sa source."""
    garde = pd.Series(False, index=dates.index)
    for choc in CHOCS.values():
        for src, d in choc["dates"].items():
            d0 = pd.Timestamp(d)
            garde |= (sources == src) & (dates >= d0 - pd.Timedelta(weeks=AVANT)) & (dates <= d0 + pd.Timedelta(weeks=APRES))
    return garde


def construire(fichier: str) -> None:
    """Lit un CSV par morceaux, garde les discours des fenêtres de chocs, tague le thème, écrit le cache."""
    sortie = CACHE / f"serie_{Path(fichier).stem}.parquet"
    if sortie.exists():
        print(f"Déjà fait : {sortie}")
        return
    dico = charger_dictionnaire()
    entete = pd.read_csv(DATA / fichier, nrows=0).columns
    cols = [c for c in COLS if c in entete]
    morceaux = []
    for i, ch in enumerate(pd.read_csv(DATA / fichier, usecols=cols, chunksize=100_000, low_memory=False)):
        if "source" not in ch.columns:
            ch["source"] = "italia"
        if "id" not in ch.columns:
            ch["id"] = ["it_" + str(k) for k in ch.index]
        ch["date"] = pd.to_datetime(ch["date"], errors="coerce")
        ch = ch[dans_une_fenetre(ch["date"], ch["source"].astype(str))].copy()
        if len(ch):
            ch["theme"] = theme_dominant(ch["clean_text"].astype(str).str.slice(0, 6000), ch["source"], dico).values
            morceaux.append(ch.drop(columns="clean_text"))
        print(f"  {fichier} : morceau {i + 1}, {len(ch)} discours gardés", flush=True)
    df = pd.concat(morceaux, ignore_index=True)
    df["id"] = df["id"].astype(str)
    for c in ["log_n_words"] + list(PROXY.values()):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(sortie, index=False)
    print(f"Écrit : {sortie} ({len(df)} discours)")


def residus(w: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Fièvre : résidu de y sur thème + mois + longueur, modèle ajusté sur les semaines avant le choc uniquement."""
    themes = sorted(w["theme"].unique())
    X = np.column_stack([np.ones(len(w))]
                        + [(w["theme"] == t).to_numpy(float) for t in themes[1:]]
                        + [(w["date"].dt.month == m).to_numpy(float) for m in range(2, 13)]
                        + [w["log_n_words"].fillna(w["log_n_words"].median()).to_numpy(float)])
    avant = (w["k"] < 0).to_numpy() & ~np.isnan(y)
    beta = np.linalg.lstsq(X[avant], y[avant], rcond=None)[0]
    return y - X @ beta


def hebdo(k: pd.Series, r: np.ndarray, masque=None) -> pd.Series:
    """Fièvre moyenne par semaine k (éventuellement sur un sous-ensemble de discours)."""
    s = pd.Series(r, index=k.index)
    if masque is not None:
        s = s[masque]
    return s.groupby(k[s.index]).mean()


def reponse(F: pd.Series, decalage: int = 0) -> pd.Series:
    """y_k = fièvre hebdomadaire − moyenne des K_BASE semaines précédant le (faux) choc, pour k = −K_BASE..K_POST."""
    F = F.copy()
    F.index = F.index + decalage
    base = F.loc[-K_BASE:-1].mean()
    return (F - base).reindex(range(-K_BASE, K_POST + 1))


def modele(k, c, A, phi):
    """Retour exponentiel vers le cliquet c."""
    return c + A * phi ** k


def ajuster(k: np.ndarray, y: np.ndarray):
    """Ajuste c + A·φ^k ; renvoie (c, A, φ, t½) ou des NaN si l'ajustement échoue."""
    ok = ~np.isnan(y)
    k, y = k[ok], y[ok]
    if len(y) < 8:
        return (np.nan,) * 4
    try:
        c0 = np.mean(y[-6:])
        (c, A, phi), _ = curve_fit(modele, k, y, p0=(c0, y[0] - c0, 0.8),
                                   bounds=([-2.0, -3.0, 0.05], [2.0, 3.0, 0.98]), maxfev=5000)
        return c, A, phi, np.log(2) / -np.log(phi)
    except (RuntimeError, ValueError):
        return (np.nan,) * 4


def effet_et_p(y: pd.Series) -> tuple[float, float]:
    """Effet moyen sur k = 0..K_EFFET et p de Welch entre semaines après et semaines de base."""
    apres, avant = y.loc[0:K_EFFET].dropna(), y.loc[-K_BASE:-1].dropna()
    if len(apres) < 3 or len(avant) < 3:
        return np.nan, np.nan
    return float(apres.mean()), float(stats.ttest_ind(apres, avant, equal_var=False).pvalue)


def analyser() -> None:
    """Calcule fièvre, demi-vie, cliquet, contagion, placebo et q de BH pour chaque choc × source × cible."""
    df = pd.concat([pd.read_parquet(p) for p in sorted(CACHE.glob("serie_*.parquet"))], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    for nom, col in PROXY.items():
        df[nom] = (df[col] - df[col].mean()) / df[col].std()
    rng = np.random.default_rng(SEED)
    lignes, courbes = [], []
    for choc, spec in CHOCS.items():
        for src, d in spec["dates"].items():
            d0 = pd.Timestamp(d)
            w = df[(df["source"] == src) & (df["date"] >= d0 - pd.Timedelta(weeks=AVANT))
                   & (df["date"] <= d0 + pd.Timedelta(weeks=APRES))].copy()
            if w["date"].max() < d0 + pd.Timedelta(weeks=K_POST) or len(w) < 500:
                print(f"  {choc}/{src} : pas assez de données après le choc, ignoré")
                continue
            w["k"] = np.floor((w["date"] - d0).dt.days / 7).astype(int)
            dans_theme = w["theme"].isin(spec["themes"])
            for cible in PROXY:
                r = residus(w, w[cible].to_numpy(float))
                y = reponse(hebdo(w["k"], r))
                kk = np.arange(0, K_POST + 1)
                yk = y.loc[0:K_POST].to_numpy(float)
                c, A, phi, t_demi = ajuster(kk, yk)
                boot = []  # bootstrap des résidus de l'ajustement (les semaines gardent leur ordre)
                if np.isfinite(t_demi):
                    ajuste = modele(kk, c, A, phi)
                    res_fit = (yk - ajuste)[~np.isnan(yk)]
                    for _ in range(N_BOOT):
                        boot.append(ajuster(kk, ajuste + rng.choice(res_fit, len(kk)))[3])
                boot = np.array(boot, dtype=float)
                boot = boot[np.isfinite(boot)]
                ic = (np.percentile(boot, 2.5), np.percentile(boot, 97.5)) if len(boot) > 20 else (np.nan, np.nan)
                effet, p = effet_et_p(y)
                e_in, p_in = effet_et_p(reponse(hebdo(w["k"], r, dans_theme.to_numpy())))
                e_out, _ = effet_et_p(reponse(hebdo(w["k"], r, (~dans_theme).to_numpy())))
                e_pla, p_pla = effet_et_p(reponse(hebdo(w["k"], r), decalage=PLACEBO))
                lignes.append(dict(choc=choc, source=src, cible=cible, n=len(w), effet=effet, p=p,
                                   effet_theme=e_in, effet_hors_theme=e_out,
                                   p_theme=p_in,
                                   contagion=e_out / e_in if (p_in is not None and p_in < 0.10) else np.nan,
                                   effet_placebo=e_pla, p_placebo=p_pla, A=A, phi=phi, cliquet=c,
                                   t_demi=t_demi, t_demi_bas=ic[0], t_demi_haut=ic[1]))
                courbes += [dict(choc=choc, source=src, cible=cible, k=int(k), y=v) for k, v in y.items()]
                print(f"  {choc:6} {src:11} {cible:7} effet={effet:+.3f} (p={p:.3f}) placebo={e_pla:+.3f} "
                      f"t½={t_demi:.1f} sem [{ic[0]:.1f}; {ic[1]:.1f}] cliquet={c:+.3f} p_thème={p_in:.2f} contagion={lignes[-1]['contagion']:.2f}",
                      flush=True)
    res = pd.DataFrame(lignes)
    ok = res["p"].notna()
    res["q"] = np.nan
    res.loc[ok, "q"] = multipletests(res.loc[ok, "p"], alpha=0.10, method="fdr_bh")[1]
    # Demi-vie et cliquet rapportés seulement si l'effet survit à BH (q < 0,10) : sinon non identifiables
    nonsig = ~(res["q"] < 0.10)
    res.loc[nonsig, ["t_demi", "t_demi_bas", "t_demi_haut", "cliquet"]] = np.nan
    res["t_demi_ic"] = [f"[{a:.1f}; {b:.1f}]" if np.isfinite(a) else "" for a, b in zip(res["t_demi_bas"], res["t_demi_haut"])]
    OUT.mkdir(exist_ok=True)
    res[res["cible"] == "arousal"][["choc", "source", "t_demi", "t_demi_ic", "cliquet", "contagion", "q"]] \
        .round(3).to_csv(OUT / "chocs.csv", index=False)
    res.round(4).to_csv(OUT / "chocs_detail.csv", index=False)
    pd.DataFrame(courbes).round(4).to_csv(OUT / "chocs_reponses.csv", index=False)
    print(res[["choc", "source", "cible", "effet", "q", "effet_placebo", "t_demi", "t_demi_ic", "cliquet", "contagion"]].round(3).to_string())
    print("Écrit : outputs/chocs.csv, chocs_detail.csv, chocs_reponses.csv")


def main() -> None:
    """Point d'entrée."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--construire", default=None, help="nom du CSV dans data/ à mettre en cache")
    ap.add_argument("--analyser", action="store_true")
    args = ap.parse_args()
    if args.construire:
        construire(args.construire)
    if args.analyser:
        analyser()


if __name__ == "__main__":
    main()
