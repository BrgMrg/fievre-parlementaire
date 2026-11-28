# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Génération de la figure récapitulative (invariance et profils natifs) pour l'article."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS_SOURCES = {
    "assemblee": "Assemblée nat.",
    "senat": "Sénat",
    "uk_commons": "Communes (UK)",
    "us_congress": "Congrès (US)",
    "italia": "Italie",
}


def build_summary_figure() -> None:
    """Produit outputs/fig_mesure_comparaison.png en 200 dpi à partir des CSV de outputs/."""
    out_dir = Path("outputs")
    inv_path = out_dir / "invariance.csv"
    prof_path = out_dir / "profils.csv"

    if not inv_path.exists() or not prof_path.exists():
        raise FileNotFoundError("invariance.csv ou profils.csv introuvable dans outputs/.")

    inv_df = pd.read_csv(inv_path)
    prof_df = pd.read_csv(prof_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)

    # Panneau gauche : corrélation natif vs NRC traduit (arousal et valence)
    sub_inv = inv_df[inv_df["mesure_native"].isin(["natif_arousal", "natif_valence"])].dropna(
        subset=["pearson_r"]
    )
    piv_inv = sub_inv.pivot(index="source", columns="mesure_native", values="pearson_r")
    sources_inv = piv_inv.index.tolist()
    x = np.arange(len(sources_inv))
    width = 0.36

    ax1.bar(
        x - width / 2,
        piv_inv.get("natif_arousal", pd.Series(0, index=sources_inv)).values,
        width,
        label="Intensité (arousal)",
        color="#1f4e78",
    )
    ax1.bar(
        x + width / 2,
        piv_inv.get("natif_valence", pd.Series(0, index=sources_inv)).values,
        width,
        label="Valence",
        color="#d97724",
    )
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS_SOURCES.get(s, s) for s in sources_inv], rotation=20, ha="right")
    ax1.set_ylabel("Corrélation de Pearson (r)")
    ax1.set_ylim(-0.05, 0.35)
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panneau droit : profils comparés sur 5 marqueurs clés
    key_markers = ["exclamatif", "technique", "appel_peuple", "empathie", "ironie"]
    piv_prof = (
        prof_df[prof_df["marqueur"].isin(key_markers)]
        .pivot(index="marqueur", columns="source", values="valeur")
        .reindex(key_markers)
    )
    colors = ["#1f4e78", "#4f81bd", "#c0504d", "#9bbb59", "#8064a2"]
    n_src = len(piv_prof.columns)
    bar_w = 0.8 / max(1, n_src)
    x2 = np.arange(len(key_markers))

    for idx, src in enumerate(piv_prof.columns):
        offset = (idx - (n_src - 1) / 2) * bar_w
        ax2.bar(
            x2 + offset,
            piv_prof[src].values,
            bar_w,
            label=LABELS_SOURCES.get(src, src),
            color=colors[idx % len(colors)],
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        ["Exclamatif", "Technique", "Appel peuple", "Empathie", "Ironie"],
        rotation=20,
        ha="right",
    )
    ax2.set_ylabel("Score moyen natif (0 à 3)")
    ax2.legend(frameon=False, fontsize=8, ncol=2)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig_path = out_dir / "fig_mesure_comparaison.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Figure sauvegardée : {fig_path}")


if __name__ == "__main__":
    build_summary_figure()