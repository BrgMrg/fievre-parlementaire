# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Génération déterministe des explications bilingues (FR/EN) à partir des agrégats."""

from itertools import permutations
import json
from pathlib import Path
import pandas as pd

NOMS_PARLEMENTS = {
    "assemblee": ("l'Assemblée nationale", "the French National Assembly"),
    "senat": ("le Sénat français", "the French Senate"),
    "uk_commons": ("la Chambre des communes", "the UK House of Commons"),
    "us_congress": ("le Congrès américain", "the US Congress"),
    "italia": ("la Chambre des députés italienne", "the Italian Chamber of Deputies"),
}

LABELS_MARQUEURS = {
    "indignation": ("l'indignation", "indignation"),
    "attaque": ("l'attaque personnelle", "personal attacks"),
    "ironie": ("l'ironie", "irony"),
    "alarme": ("le registre d'alarme", "alarmist framing"),
    "solennite": ("la solennité", "solemnity"),
    "empathie": ("l'empathie", "empathy"),
    "enthousiasme": ("l'enthousiasme", "enthusiasm"),
    "exclamatif": ("le ton exclamatif", "exclamatory tone"),
    "appel_peuple": ("l'appel au peuple", "appeals to the people"),
    "technique": ("le registre technique", "technical register"),
}


def format_pair_explanation(
    src_a: str,
    src_b: str,
    profils_pivot: pd.DataFrame,
    inv_df: pd.DataFrame,
) -> dict[str, str]:
    """Construit 3 phrases analytiques en FR et EN pour la paire (src_a, src_b)."""
    nom_a_fr, nom_a_en = NOMS_PARLEMENTS.get(src_a, (src_a, src_a))
    nom_b_fr, nom_b_en = NOMS_PARLEMENTS.get(src_b, (src_b, src_b))

    # 1. Plus grand écart de marqueur rhétorique natif entre A et B
    diffs = profils_pivot[src_a] - profils_pivot[src_b]
    top_marker = str(diffs.abs().idxmax())
    val_a = float(profils_pivot.loc[top_marker, src_a])
    val_b = float(profils_pivot.loc[top_marker, src_b])
    m_fr, m_en = LABELS_MARQUEURS.get(top_marker, (top_marker, top_marker))

    if val_a >= val_b:
        p1_fr = (
            f"Sur nos marqueurs calculés en langue d'origine, {nom_a_fr} se distingue de {nom_b_fr} "
            f"surtout par {m_fr} ({val_a:.2f} contre {val_b:.2f} sur 3)."
        )
        p1_en = (
            f"On native-language markers, {nom_a_en} stands out from {nom_b_en} "
            f"mainly on {m_en} ({val_a:.2f} vs {val_b:.2f} out of 3)."
        )
    else:
        p1_fr = (
            f"Sur nos marqueurs calculés en langue d'origine, {nom_b_fr} dépasse {nom_a_fr} "
            f"notamment sur {m_fr} ({val_b:.2f} contre {val_a:.2f} sur 3)."
        )
        p1_en = (
            f"On native-language markers, {nom_b_en} exceeds {nom_a_en} "
            f"particularly on {m_en} ({val_b:.2f} vs {val_a:.2f} out of 3)."
        )

    # 2. Corrélation d'invariance (arousal natif vs NRC traduit)
    sub_a = inv_df[(inv_df["source"] == src_a) & (inv_df["mesure_native"] == "natif_arousal")]
    sub_b = inv_df[(inv_df["source"] == src_b) & (inv_df["mesure_native"] == "natif_arousal")]
    r_a = float(sub_a["pearson_r"].iloc[0]) if not sub_a.empty else float("nan")
    r_b = float(sub_b["pearson_r"].iloc[0]) if not sub_b.empty else float("nan")

    if pd.notna(r_a) and pd.notna(r_b):
        p2_fr = (
            f"La corrélation entre l'intensité native et le score NRC fourni atteint r={r_a:.2f} "
            f"pour {nom_a_fr} contre r={r_b:.2f} pour {nom_b_fr}, confirmant que les scores traduits "
            f"ne mesurent pas exactement le même phénomène selon le pays."
        )
        p2_en = (
            f"Correlation between native intensity and the provided NRC score reaches r={r_a:.2f} "
            f"for {nom_a_en} versus r={r_b:.2f} for {nom_b_en}, confirming that translated scores "
            f"do not capture the exact same phenomenon across countries."
        )
    else:
        p2_fr = (
            "Les scores lexicaux fournis étant calculés sur une traduction anglaise pour les "
            "parlements non anglophones, nos marqueurs natifs évitent ce biais linguistique."
        )
        p2_en = (
            "Because provided lexical features rely on English translation for non-English "
            "parliaments, our native markers avoid this translation artifact."
        )

    # 3. Précaution méthodologique (article 7 bis : agrégats uniquement)
    p3_fr = (
        "Ces écarts reflètent des différences agrégées de style institutionnel et de sujets débattus, "
        "et non des comportements individuels."
    )
    p3_en = (
        "These gaps reflect aggregate differences in institutional style and debated topics, "
        "not individual behavior."
    )

    return {
        "a": src_a,
        "b": src_b,
        "texte": f"{p1_fr} {p2_fr} {p3_fr}",
        "texte_en": f"{p1_en} {p2_en} {p3_en}",
    }


def run_generate_explications() -> None:
    """Lit invariance.csv et profils.csv et écrit outputs/explications.json."""
    out_dir = Path("outputs")
    profils_path = out_dir / "profils.csv"
    inv_path = out_dir / "invariance.csv"

    if not profils_path.exists() or not inv_path.exists():
        raise FileNotFoundError(
            "outputs/profils.csv ou outputs/invariance.csv introuvable. Lance d'abord export_profils et invariance."
        )

    profils_df = pd.read_csv(profils_path)
    inv_df = pd.read_csv(inv_path)

    profils_pivot = profils_df.pivot(index="marqueur", columns="source", values="valeur")
    sources = sorted(profils_pivot.columns.tolist())

    explications = [
        format_pair_explanation(src_a, src_b, profils_pivot, inv_df)
        for src_a, src_b in permutations(sources, 2)
    ]

    out_json = out_dir / "explications_nassim.json"
    with out_json.open("w", encoding="utf-8") as fp:
        json.dump(explications, fp, ensure_ascii=False, indent=2)

    print(f"Explications générées dans {out_json} ({len(explications)} paires).")
    if explications:
        print("\nExemple (première paire) :")
        print(explications[0]["texte"])


if __name__ == "__main__":
    run_generate_explications()