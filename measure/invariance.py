# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Test d'invariance inter-langues : corrélation entre scores natifs et scores traduits par parlement."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from measure.codebook import MARQUEURS, SEED

np.random.seed(SEED)


def safe_corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    """Calcule une corrélation (Pearson ou Spearman) en évitant les divisions par zéro."""
    mask = np.isfinite(x) & np.isfinite(y)
    x_clean = x[mask]
    y_clean = y[mask]
    if len(x_clean) < 10 or np.std(x_clean) < 1e-12 or np.std(y_clean) < 1e-12:
        return float("nan")
    s_x = pd.Series(x_clean)
    s_y = pd.Series(y_clean)
    return float(s_x.corr(s_y, method=method))


def load_provided_features(paths: list[tuple[Path, str | None]]) -> pd.DataFrame:
    """Charge en float32 uniquement les colonnes utiles (id, source, nrc_, en_, ctx_, native_)."""
    frames = []
    prefixes = ("nrc_", "en_", "ctx_", "native_")

    for filepath, default_src in paths:
        if not filepath.exists():
            continue
        header = pd.read_csv(filepath, nrows=0).columns.tolist()
        feat_cols = [c for c in header if c.startswith(prefixes)]
        meta_cols = [c for c in ["id", "source"] if c in header]

        dtype_map = {c: np.float32 for c in feat_cols}
        df = pd.read_csv(filepath, usecols=meta_cols + feat_cols, dtype=dtype_map)

        if "id" not in df.columns:
            prefix = default_src or "row"
            df["id"] = [f"{prefix}_{i}" for i in range(len(df))]
        if "source" not in df.columns:
            df["source"] = default_src if default_src else "unknown"

        df["source"] = df["source"].astype(str)
        frames.append(df)

    if not frames:
        raise FileNotFoundError("Aucun fichier de données trouvé dans data/ pour le test d'invariance.")
    return pd.concat(frames, ignore_index=True)


def compute_native_composites(df: pd.DataFrame) -> pd.DataFrame:
    """Construit deux indices synthétiques natifs (valence et arousal) à partir des 10 marqueurs."""
    pos_cols = [c for c in ["enthousiasme", "empathie", "solennite"] if c in df.columns]
    neg_cols = [c for c in ["indignation", "attaque", "alarme"] if c in df.columns]
    arousal_cols = [
        c for c in ["indignation", "attaque", "alarme", "exclamatif", "appel_peuple"] if c in df.columns
    ]

    out = df.copy()
    out["natif_valence"] = out[pos_cols].mean(axis=1) - out[neg_cols].mean(axis=1)
    out["natif_arousal"] = out[arousal_cols].mean(axis=1)
    return out


def run_invariance(sample_only: bool = False) -> None:
    """Exécute le test d'invariance par parlement et écrit outputs/invariance.csv."""
    data_dir = Path("data")
    out_dir = Path("outputs")
    marqueurs_path = out_dir / "marqueurs.parquet"

    if not marqueurs_path.exists():
        raise FileNotFoundError(
            "outputs/marqueurs.parquet introuvable. Lance d'abord python -m measure.score_unsupervised."
        )

    marqueurs_df = pd.read_parquet(marqueurs_path)
    marqueurs_df = compute_native_composites(marqueurs_df)

    if sample_only:
        paths = [(data_dir / "sample_x_test.csv", None)]
    else:
        paths = [
            (data_dir / "x_train_final.csv", None),
            (data_dir / "x_test_final.csv", None),
            (data_dir / "x_Italia.csv", "italia"),
        ]
        if not (data_dir / "x_Italia.csv").exists():
            raise FileNotFoundError("data/x_Italia.csv introuvable : l'invariance de l'Italie ne serait pas calculée.")

    features_df = load_provided_features(paths)
    merged = marqueurs_df.merge(features_df, on=["id", "source"], how="inner")

    if merged.empty:
        raise ValueError("Aucune correspondance d'id trouvée entre marqueurs.parquet et les CSV.")

    # Cibles traduites principales demandées par Bérenger
    targets = [c for c in ["nrc_V_mean", "nrc_A_mean"] if c in merged.columns]
    if not targets:
        print(f"Colonnes disponibles : {[c for c in merged.columns if c.startswith('nrc_')][:10]}")
        raise KeyError("Les colonnes nrc_V_mean et nrc_A_mean sont absentes du fichier.")

    rows = []
    for source, group in merged.groupby("source", sort=True):
        n_docs = len(group)
        # 1. Corrélation indices synthétiques natifs vs scores NRC (traduits)
        pairs = [
            ("natif_valence", "nrc_V_mean"),
            ("natif_arousal", "nrc_A_mean"),
        ]
        # 2. Corrélation de chaque marqueur individuel avec nrc_V_mean et nrc_A_mean
        for m in MARQUEURS:
            if m in group.columns:
                pairs.append((m, "nrc_V_mean"))
                pairs.append((m, "nrc_A_mean"))

        for col_natif, col_traduit in pairs:
            if col_traduit not in group.columns:
                continue
            r_pearson = safe_corr(
                group[col_natif].to_numpy(dtype=np.float32),
                group[col_traduit].to_numpy(dtype=np.float32),
                method="pearson",
            )
            r_spearman = safe_corr(
                group[col_natif].to_numpy(dtype=np.float32),
                group[col_traduit].to_numpy(dtype=np.float32),
                method="spearman",
            )
            rows.append(
                {
                    "source": source,
                    "n_discours": n_docs,
                    "mesure_native": col_natif,
                    "mesure_traduite": col_traduit,
                    "pearson_r": round(r_pearson, 4) if np.isfinite(r_pearson) else np.nan,
                    "spearman_rho": round(r_spearman, 4) if np.isfinite(r_spearman) else np.nan,
                }
            )

    res_df = pd.DataFrame(rows)
    out_csv = out_dir / "invariance.csv"
    res_df.to_csv(out_csv, index=False)

    print(f"Test d'invariance sauvegardé dans {out_csv} ({len(merged)} discours analysés) :\n")
    summary = res_df[res_df["mesure_native"].isin(["natif_valence", "natif_arousal"])]
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test d'invariance entre scores natifs et traduits.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Exécute le test sur data/sample_x_test.csv (10 000 lignes).",
    )
    args = parser.parse_args()
    run_invariance(sample_only=args.sample)