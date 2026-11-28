# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Explications par paire de parlements (FR/EN) pour l'écran « Pourquoi ? » du site.

Règles :
- uniquement des agrégats, aucun nom de personne ;
- les marqueurs de measure/ sont normalisés par rangs DANS chaque langue : on ne compare leurs niveaux
  qu'entre parlements de même langue (Assemblée/Sénat, Communes/Congrès) ;
- pour les paires entre langues, on rapporte la décomposition du score proxy et on dit ce qu'elle ne permet pas de conclure.

Lit outputs/decomposition.csv ; écrit outputs/explications.json (à relire par un humain avant publication).
Lancement : python -m compare.explications
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path("outputs")
NOM = {"assemblee": ("l'Assemblée nationale", "the French National Assembly"),
       "senat": ("le Sénat", "the French Senate"),
       "uk_commons": ("la Chambre des communes", "the UK House of Commons"),
       "us_congress": ("le Congrès américain", "the US Congress"),
       "italia": ("la Chambre des députés italienne", "the Italian Chamber of Deputies")}
TRADUIT = {"assemblee", "senat", "italia"}

# Comparaisons au sein d'une même langue, chiffres issus de measure/ (marqueurs en langue d'origine, 0 à 3).
MEME_LANGUE = {
    ("assemblee", "senat"): (
        "Au sein du français, le Sénat se distingue surtout par un registre plus technique que l'Assemblée "
        "(0,81 contre 0,54 sur 3, marqueurs lus en langue d'origine). ",
        "Within French, the Senate stands out mainly through a more technical register than the Assembly "
        "(0.81 vs 0.54 out of 3, markers read in the original language). "),
    ("uk_commons", "us_congress"): (
        "Au sein de l'anglais, le Congrès apparaît plus exclamatif que les Communes (1,26 contre 0,43 sur 3), "
        "mais ce marqueur compte aussi les formules d'adresse (« Mr. President », « Madam Speaker »), plus "
        "systématiques au Congrès : c'est autant une différence de rituel que de ton. ",
        "Within English, Congress looks more exclamatory than the Commons (1.26 vs 0.43 out of 3), but this marker "
        "also counts forms of address (“Mr. President”, “Madam Speaker”), which are more systematic in Congress: "
        "it is as much a difference of ritual as of tone. "),
}


def fmt(x: float, lang: str) -> str:
    """Nombre signé à 2 décimales, virgule en français."""
    s = f"{x:+.2f}"
    return s.replace(".", ",") if lang == "fr" else s


def texte(a: str, b: str, r: pd.Series) -> tuple[str, str]:
    """Rédige l'explication FR et EN de la paire a − b à partir de la ligne de décomposition (valence z)."""
    fr_a, en_a = NOM[a]
    fr_b, en_b = NOM[b]
    cle = (a, b) if (a, b) in MEME_LANGUE else (b, a)
    if abs(r.ecart) < 0.05:
        fr = (f"Sur le score proxy d'émotion (lexique NRC), l'écart de valence entre {fr_a} et {fr_b} est négligeable "
              f"({fmt(r.ecart, 'fr')} écart-type). ")
        en = (f"On the proxy emotion score (NRC lexicon), the valence gap between {en_a} and {en_b} is negligible "
              f"({fmt(r.ecart, 'en')} standard deviations). ")
    else:
        fr = (f"Sur le score proxy d'émotion (lexique NRC), l'écart de valence entre {fr_a} et {fr_b} est de "
              f"{fmt(r.ecart, 'fr')} écart-type ; la part liée aux sujets débattus est de {fmt(r.composition, 'fr')} : "
              f"l'essentiel tient à la manière de parler. ")
        en = (f"On the proxy emotion score (NRC lexicon), the valence gap between {en_a} and {en_b} is "
              f"{fmt(r.ecart, 'en')} standard deviations; the part due to the topics debated is {fmt(r.composition, 'en')}: "
              f"most of it lies in how they speak. ")
    if cle in MEME_LANGUE:
        fr += MEME_LANGUE[cle][0]
        en += MEME_LANGUE[cle][1]
    elif (a in TRADUIT) != (b in TRADUIT):
        fr += ("Attention : ce score est calculé sur une traduction anglaise pour l'un des deux parlements et sur le "
               "texte natif pour l'autre ; l'écart mêle donc style parlementaire et effet de la traduction, que nos "
               "données ne permettent pas encore de séparer. ")
        en += ("Caution: this score is computed on an English translation for one parliament and on the native text "
               "for the other, so the gap mixes parliamentary style with a translation effect that our data cannot "
               "yet separate. ")
    else:
        fr += ("Les deux parlements sont mesurés sur une traduction anglaise, mais depuis deux langues différentes ; "
               "l'effet de la traduction peut donc différer. ")
        en += ("Both parliaments are measured on an English translation, but from two different languages, so the "
               "translation effect may differ. ")
    fr += "Résultats agrégés et expérimentaux, qui ne décrivent aucun comportement individuel."
    en += "Aggregate, experimental results that describe no individual behaviour."
    return fr, en


def main() -> None:
    """Génère les explications dans les deux sens pour chaque paire de la décomposition."""
    d = pd.read_csv(OUT / "decomposition.csv")
    d = d[d["cible"].str.startswith("valence_z")]
    sortie = []
    for r in d.itertuples():
        for a, b, sgn in [(r.a, r.b, 1), (r.b, r.a, -1)]:
            ligne = pd.Series({"ecart": sgn * r.ecart, "composition": sgn * r.composition})
            fr, en = texte(a, b, ligne)
            sortie.append({"a": a, "b": b, "texte": fr, "texte_en": en})
    (OUT / "explications.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Écrit : outputs/explications.json ({len(sortie)} paires orientées)")
    print(sortie[0]["texte"])
    print(sortie[4]["texte"])


if __name__ == "__main__":
    main()
