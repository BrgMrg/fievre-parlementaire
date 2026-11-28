# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Validation de la stabilité (ICC) et export d'un échantillon de relecture humaine."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from measure.codebook import LEXIQUES, MARQUEURS, SEED, SOURCE_TO_LANG
from measure.score_unsupervised import (
    compute_structural_bonuses,
    load_split_texts,
    scale_to_zero_three,
)


def compute_icc_2_1(ratings: np.ndarray) -> float:
    """Calcule le coefficient de corrélation intraclasse ICC(2,1) sur une matrice (n, k)."""
    n, k = ratings.shape
    if n < 2 or k < 2:
        return 0.0

    mean_total = np.mean(ratings)
    mean_subjects = np.mean(ratings, axis=1, keepdims=True)
    mean_raters = np.mean(ratings, axis=0, keepdims=True)

    ss_subjects = k * np.sum((mean_subjects - mean_total) ** 2)
    ss_raters = n * np.sum((mean_raters - mean_total) ** 2)
    ss_error = np.sum((ratings - mean_subjects - mean_raters + mean_total) ** 2)

    ms_subjects = ss_subjects / (n - 1)
    ms_raters = ss_raters / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denom = ms_subjects + (k - 1) * ms_error + (k / n) * (ms_raters - ms_error)
    if denom <= 1e-12:
        return 0.0
    return float((ms_subjects - ms_error) / denom)


def echantillon_italie(path: Path, n: int, rng: np.random.Generator) -> pd.DataFrame | None:
    """Tire environ n discours italiens au hasard (lecture par morceaux), même convention d'id que score_unsupervised."""
    if not path.exists():
        print(f"Attention : {path} introuvable, pas de validation pour l'italien.")
        return None
    entete = pd.read_csv(path, nrows=0).columns
    col = "clean_text" if "clean_text" in entete else "text"
    total = sum(len(ch) for ch in pd.read_csv(path, usecols=[col], chunksize=200_000))
    p = min(1.0, 1.5 * n / max(1, total))
    morceaux, debut = [], 0
    for ch in pd.read_csv(path, usecols=[col], chunksize=200_000):
        ids = [f"italia_{i}" for i in range(debut, debut + len(ch))]
        debut += len(ch)
        garde = rng.random(len(ch)) < p
        morceaux.append(pd.DataFrame({"id": np.array(ids)[garde], "source": "italia",
                                      "clean_text": ch[col].to_numpy()[garde]}))
    it = pd.concat(morceaux, ignore_index=True).head(n)
    print(f"Échantillon italien pour la validation : {len(it)} discours")
    return it


def run_validation(n_perturbations: int = 5, drop_ratio: float = 0.20) -> None:
    """Évalue l'ICC(2,1) par sous-échantillonnage lexical et exporte 30 discours à relire."""
    rng = np.random.default_rng(SEED)
    data_dir = Path("data")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_path = data_dir / "sample_x_test.csv"
    df = load_split_texts(sample_path)
    # sample_x_test.csv ne contient que les 4 parlements du train : sans échantillon italien,
    # validation_icc.csv n'a aucune ligne « it » et export_json écarte tous les profils de l'Italie.
    italia = echantillon_italie(data_dir / "x_Italia.csv", n=max(1, len(df) // max(1, df["source"].nunique())), rng=np.random.default_rng(SEED + 1))  # tirage à part : ICC fr/en inchangés
    if italia is not None:
        df = pd.concat([df, italia], ignore_index=True)
    df["lang"] = df["source"].map(SOURCE_TO_LANG)
    df = df.dropna(subset=["lang"]).reset_index(drop=True)

    icc_records = []
    full_scores_by_lang = []

    for lang, group in df.groupby("lang", sort=False):
        lang_str = str(lang)
        texts = group["clean_text"]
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

        lang_scored = pd.DataFrame(
            {"id": group["id"].values, "source": group["source"].values, "lang": lang_str}
        )

        for marqueur in MARQUEURS:
            terms = LEXIQUES[marqueur][lang_str]
            replicates = []

            for rep in range(n_perturbations):
                if rep == 0 or len(terms) <= 2:
                    sub_terms = terms
                else:
                    keep_n = max(1, int(round(len(terms) * (1.0 - drop_ratio))))
                    sub_terms = rng.choice(terms, size=keep_n, replace=False).tolist()

                indices = [vocab[t] for t in sub_terms if t in vocab]
                if indices:
                    raw = np.asarray(tfidf_matrix[:, indices].sum(axis=1)).ravel().astype(np.float32)
                else:
                    raw = np.zeros(len(group), dtype=np.float32)

                if marqueur == "exclamatif":
                    raw = raw + np.float32(2.0) * excl_bonus
                elif marqueur == "technique":
                    raw = raw + np.float32(2.0) * digit_bonus

                scaled = scale_to_zero_three(raw)
                replicates.append(scaled)
                if rep == 0:
                    lang_scored[marqueur] = scaled

            ratings_matrix = np.column_stack(replicates)
            icc_val = compute_icc_2_1(ratings_matrix)
            coverage = float((replicates[0] > 0).mean())

            icc_records.append(
                {
                    "lang": lang_str,
                    "marqueur": marqueur,
                    "icc_2_1": round(icc_val, 3),
                    "couverture_non_nulle": round(coverage, 3),
                    "valide_icc_0_5": icc_val >= 0.5,
                }
            )

        full_scores_by_lang.append(lang_scored)

    icc_df = pd.DataFrame(icc_records)
    icc_path = out_dir / "validation_icc.csv"
    icc_df.to_csv(icc_path, index=False)
    print(f"Rapport ICC sauvegardé dans {icc_path} :")
    print(icc_df.groupby("marqueur")[["icc_2_1", "couverture_non_nulle"]].mean().round(3))

    # Sélection de 30 discours (3 par marqueur) pour la relecture humaine
    all_scored = pd.concat(full_scores_by_lang, ignore_index=True)
    merged = all_scored.merge(df[["id", "clean_text"]], on="id", how="left")
    review_rows = []
    for marqueur in MARQUEURS:
        top_docs = merged.sort_values(marqueur, ascending=False).head(3)
        for _, row in top_docs.iterrows():
            review_rows.append(
                {
                    "marqueur_cible": marqueur,
                    "score_modele": round(float(row[marqueur]), 3),
                    "source": row["source"],
                    "extrait_300_car": row["clean_text"][:300].replace("\n", " "),
                    "accord_humain_0_ou_1": "",
                }
            )

    review_path = out_dir / "validation_humaine.csv"
    pd.DataFrame(review_rows).to_csv(review_path, index=False)
    print(f"Échantillon de relecture humaine prêt : {review_path} (30 lignes).")


if __name__ == "__main__":
    run_validation()