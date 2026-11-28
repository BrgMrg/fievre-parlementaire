# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Calcul non supervisé des 10 marqueurs rhétoriques (échelle 0 à 3) par langue."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from measure.codebook import LEXIQUES, MARQUEURS, SEED, SOURCE_TO_LANG

np.random.seed(SEED)


def load_split_texts(filepath: Path, default_source: str | None = None) -> pd.DataFrame:
    """Charge uniquement les colonnes id, source et clean_text d'un fichier CSV."""
    header = pd.read_csv(filepath, nrows=0).columns.tolist()
    text_col = "clean_text" if "clean_text" in header else "text"
    cols_to_read = [c for c in ["id", "source", text_col] if c in header]

    df = pd.read_csv(filepath, usecols=cols_to_read)
    if text_col != "clean_text":
        df = df.rename(columns={text_col: "clean_text"})

    if "id" not in df.columns:
        prefix = default_source or "row"
        df["id"] = [f"{prefix}_{i}" for i in range(len(df))]

    if "source" not in df.columns:
        df["source"] = default_source if default_source else "unknown"

    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    df["source"] = df["source"].astype(str)
    return df[["id", "source", "clean_text"]]


def compute_structural_bonuses(texts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Calcule deux indices de surface : densité de ponctuation (!/?) et de chiffres."""
    lengths = texts.str.len().clip(lower=1).to_numpy(dtype=np.float32)
    excl_quest = (texts.str.count(r"[!?]")).to_numpy(dtype=np.float32) / lengths
    digits = (texts.str.count(r"\d")).to_numpy(dtype=np.float32) / lengths
    return excl_quest, digits


def scale_to_zero_three(raw_scores: np.ndarray) -> np.ndarray:
    """Ramène un vecteur de scores positifs sur [0, 3] via les rangs des valeurs non nulles."""
    scaled = np.zeros(len(raw_scores), dtype=np.float32)
    pos_mask = raw_scores > 0
    n_pos = int(pos_mask.sum())
    if n_pos == 0:
        return scaled

    pos_vals = raw_scores[pos_mask]
    ranks = pd.Series(pos_vals).rank(method="average").to_numpy(dtype=np.float32)
    scaled[pos_mask] = np.float32(3.0) * (ranks / np.float32(n_pos))
    return scaled


def score_language_subset(df_lang: pd.DataFrame, lang: str) -> pd.DataFrame:
    """Calcule les 10 marqueurs (0 à 3) pour tous les discours d'une même langue."""
    texts = df_lang["clean_text"]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=50_000,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    vocab = vectorizer.vocabulary_
    excl_bonus, digit_bonus = compute_structural_bonuses(texts)

    result = pd.DataFrame(
        {
            "id": df_lang["id"].values,
            "source": df_lang["source"].values,
        }
    )

    for marqueur in MARQUEURS:
        terms = LEXIQUES[marqueur][lang]
        term_indices = [vocab[t] for t in terms if t in vocab]

        if term_indices:
            raw = np.asarray(tfidf_matrix[:, term_indices].sum(axis=1)).ravel().astype(np.float32)
        else:
            raw = np.zeros(len(df_lang), dtype=np.float32)

        if marqueur == "exclamatif":
            raw = raw + np.float32(2.0) * excl_bonus
        elif marqueur == "technique":
            raw = raw + np.float32(2.0) * digit_bonus

        result[marqueur] = scale_to_zero_three(raw)

    return result


def run_scoring(sample_only: bool = False, sans_italie: bool = False) -> None:
    """Exécute le pipeline complet et sauvegarde outputs/marqueurs.parquet."""
    data_dir = Path("data")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    if sample_only:
        sample_path = data_dir / "sample_x_test.csv"
        print(f"Mode test rapide sur {sample_path}...")
        frames.append(load_split_texts(sample_path))
    else:
        files_to_load = [
            (data_dir / "x_train_final.csv", None),
            (data_dir / "x_test_final.csv", None),
            (data_dir / "x_Italia.csv", "italia"),
        ]
        for path, def_src in files_to_load:
            if path.exists():
                print(f"Chargement de {path}...")
                frames.append(load_split_texts(path, default_source=def_src))
            elif def_src == "italia" and not sans_italie:
                raise FileNotFoundError(
                    f"{path} introuvable : sans lui, l'Italie n'a ni profils ni invariance sur le site. "
                    "Copie x_Italia.csv dans data/ ou relance avec --sans-italie."
                )
            else:
                print(f"Attention : fichier introuvable ignoré -> {path}")

    if not frames:
        raise FileNotFoundError("Aucun fichier de données trouvé dans data/.")

    full_df = pd.concat(frames, ignore_index=True)
    full_df["lang"] = full_df["source"].map(SOURCE_TO_LANG)
    full_df = full_df.dropna(subset=["lang"]).reset_index(drop=True)

    scored_parts = []
    for lang, group in full_df.groupby("lang", sort=False):
        print(f"Calcul des marqueurs pour la langue '{lang}' ({len(group)} discours)...")
        scored_parts.append(score_language_subset(group, str(lang)))

    final_df = pd.concat(scored_parts, ignore_index=True)
    ordered_cols = ["id", "source"] + MARQUEURS
    final_df = final_df[ordered_cols]

    output_path = out_dir / "marqueurs.parquet"
    final_df.to_parquet(output_path, index=False)
    print(f"Terminé ! Fichier sauvegardé : {output_path} ({len(final_df)} lignes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scoring non supervisé des marqueurs rhétoriques.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Teste uniquement sur data/sample_x_test.csv (10 000 lignes).",
    )
    parser.add_argument("--sans-italie", action="store_true", help="Autorise l'absence de data/x_Italia.csv.")
    args = parser.parse_args()
    run_scoring(sample_only=args.sample, sans_italie=args.sans_italie)