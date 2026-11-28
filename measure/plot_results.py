# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Génération de la figure récapitulative (validité convergente et profils intra-langue)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS_SOURCES = {
    "assemblee": "Assemblée nat.",
    "senat": "Sénat",
    "uk_commons": "Communes (UK)",
    "us_congress": "Congrès (US)",
}


def plot_language_panel(
    ax: plt.Axes,
    piv_prof: pd.DataFrame,
    sources: list[str],
    key_markers: list[str],
    labels_markers: list[str],
    panel_title: str,
    colors: list[str],
) -> None:
    """Trace un diagramme en barres comparant deux parlements de même langue."""
    present = [s for s in sources if s in piv_prof.columns]
    if not present:
        return

    x = np.arange(len(key_markers))
    bar_w = 0.36
    for idx, src in enumerate(present):
        offset = (idx - (len(present) - 1) / 2) * bar_w
        ax.bar(
            x + offset,
            piv_prof[src].values,
            bar_w,
            label=LABELS_SOURCES.get(src, src),
            color=colors[idx % len(colors)],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels_markers, rotation=20, ha="right")
    ax.set_ylim(0, 1.45)
    ax.set_title(panel_title, fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build_summary_figure() -> None:
    """Produit outputs/fig_mesure_comparaison.png en 200 dpi (comparaison intra-langue)."""
    out_dir = Path("outputs")
    inv_path = out_dir / "invariance.csv"
    prof_path = out_dir / "profils.csv"

    if not inv_path.exists() or not prof_path.exists():
        raise FileNotFoundError("invariance.csv ou profils.csv introuvable dans outputs/.")

    inv_df = pd.read_csv(inv_path)
    prof_df = pd.read_csv(prof_path)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=200)

    # Panneau 1 : Validité convergente (marqueurs natifs vs NRC)
    sub_inv = inv_df[inv_df["mesure_native"].isin(["natif_arousal", "natif_valence"])].dropna(
        subset=["pearson_r"]
    )
    piv_inv = sub_inv.pivot(index="source", columns="mesure_native", values="pearson_r")
    sources_inv = [s for s in ["assemblee", "senat", "uk_commons", "us_congress"] if s in piv_inv.index]
    piv_inv = piv_inv.reindex(sources_inv)

    x1 = np.arange(len(sources_inv))
    w1 = 0.36
    ax1.bar(
        x1 - w1 / 2,
        piv_inv["natif_arousal"].values,
        w1,
        label="Intensité (arousal)",
        color="#1f4e78",
    )
    ax1.bar(
        x1 + w1 / 2,
        piv_inv["natif_valence"].values,
        w1,
        label="Valence",
        color="#d97724",
    )
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([LABELS_SOURCES.get(s, s) for s in sources_inv], rotation=20, ha="right")
    ax1.set_ylabel("Corrélation de Pearson (r)")
    ax1.set_ylim(-0.05, 0.32)
    ax1.set_title("Validité convergente (vs NRC)", fontsize=10)
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panneaux 2 et 3 : Comparaison strictement intra-langue
    key_markers = ["exclamatif", "technique", "appel_peuple", "empathie", "ironie"]
    labels_markers = ["Exclamatif", "Technique", "Appel peuple", "Empathie", "Ironie"]
    piv_prof = (
        prof_df[prof_df["marqueur"].isin(key_markers)]
        .pivot(index="marqueur", columns="source", values="valeur")
        .reindex(key_markers)
    )

    plot_language_panel(
        ax2,
        piv_prof,
        ["assemblee", "senat"],
        key_markers,
        labels_markers,
        "Comparaison interne — Français",
        ["#1f4e78", "#6fa8dc"],
    )
    ax2.set_ylabel("Score moyen (échelle 0 à 3)")

    plot_language_panel(
        ax3,
        piv_prof,
        ["uk_commons", "us_congress"],
        key_markers,
        labels_markers,
        "Comparaison interne — Anglais",
        ["#c0504d", "#9bbb59"],
    )

    plt.tight_layout()
    fig_path = out_dir / "fig_mesure_comparaison.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Figure mise à jour : {fig_path}")


if __name__ == "__main__":
    build_summary_figure()