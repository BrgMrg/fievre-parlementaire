# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Agrégation des profils rhétoriques moyens par parlement pour l'export data.json."""

from pathlib import Path
import pandas as pd

from measure.codebook import MARQUEURS


def build_profils_summary() -> None:
    """Calcule la moyenne de chaque marqueur par source et écrit outputs/profils.csv."""
    out_dir = Path("outputs")
    marqueurs_path = out_dir / "marqueurs.parquet"

    if not marqueurs_path.exists():
        raise FileNotFoundError(
            "outputs/marqueurs.parquet introuvable. Lance d'abord python -m measure.score_unsupervised."
        )

    df = pd.read_parquet(marqueurs_path)
    available_markers = [m for m in MARQUEURS if m in df.columns]

    rows = []
    for source, group in df.groupby("source", sort=True):
        for marqueur in available_markers:
            rows.append(
                {
                    "source": str(source),
                    "marqueur": marqueur,
                    "valeur": round(float(group[marqueur].mean()), 3),
                }
            )

    profils_df = pd.DataFrame(rows)
    out_csv = out_dir / "profils.csv"
    profils_df.to_csv(out_csv, index=False)
    print(f"Profils sauvegardés dans {out_csv} ({len(profils_df)} lignes) :")
    print(profils_df.pivot(index="marqueur", columns="source", values="valeur"))


if __name__ == "__main__":
    build_profils_summary()