# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Thème dominant d'un discours à partir de dictionnaire_thematiques_parlement.xlsx (10 onglets × 50 termes).

Remplace tag_themes de tache2 (dossier vide). Le texte est lu dans sa langue d'origine :
FR pour assemblee/senat, EN pour uk_commons/us_congress, IT pour italia.
Un terme marqué « Polysémique = oui » compte pour POIDS_POLYSEMIQUE.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

DICO = Path("data/dictionnaire_thematiques_parlement.xlsx")
POIDS_POLYSEMIQUE = 0.5
LANGUE = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en", "italia": "it"}
COL_LANGUE = {"fr": "Terme (FR)", "en": "English", "it": "Italiano"}
AUCUN = "aucun"


def charger_dictionnaire(path: Path = DICO) -> pd.DataFrame:
    """Lit les 10 onglets et renvoie un tableau long : theme, fr, en, it, poids."""
    lignes = []
    for onglet, df in pd.read_excel(path, sheet_name=None, header=None).items():
        entete = df.index[df.iloc[:, 1].astype(str).str.strip() == "Terme (FR)"][0]
        t = df.iloc[entete + 1:].copy()
        t.columns = [str(c).strip() for c in df.iloc[entete]]
        t = t.dropna(subset=["Terme (FR)"])
        poly = t["Polysémique"].astype(str).str.strip().str.lower().eq("oui")
        theme = onglet.split(" ", 1)[1] if onglet[:2].isdigit() else onglet
        lignes.append(pd.DataFrame({
            "theme": theme,
            "fr": t["Terme (FR)"].astype(str).str.strip(),
            "en": t["English"].astype(str).str.strip(),
            "it": t["Italiano"].astype(str).str.strip(),
            "poids": np.where(poly, POIDS_POLYSEMIQUE, 1.0),
        }))
    return pd.concat(lignes, ignore_index=True)


def _matrice(dico: pd.DataFrame, langue: str):
    """Construit le vectoriseur à vocabulaire fixe et la matrice terme → thème pondérée pour une langue."""
    base = CountVectorizer(lowercase=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    analyse = base.build_analyzer()
    themes = sorted(dico["theme"].unique())
    vocab, poids = {}, []
    for _, r in dico.iterrows():
        cle = " ".join(analyse(r[langue]))
        if not cle:
            continue
        if cle not in vocab:
            vocab[cle] = len(vocab)
            poids.append(np.zeros(len(themes)))
        poids[vocab[cle]][themes.index(r["theme"])] = max(poids[vocab[cle]][themes.index(r["theme"])], r["poids"])
    nmax = max(len(k.split()) for k in vocab)
    vec = CountVectorizer(lowercase=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b",
                          vocabulary=vocab, ngram_range=(1, nmax))
    return vec, np.vstack(poids), themes


def theme_dominant(textes: pd.Series, sources: pd.Series, dico: pd.DataFrame | None = None) -> pd.Series:
    """Renvoie le thème dominant de chaque discours (AUCUN si aucun terme du dictionnaire n'apparaît)."""
    dico = charger_dictionnaire() if dico is None else dico
    sortie = pd.Series(AUCUN, index=textes.index, dtype=object)
    langues = sources.astype(str).map(LANGUE)
    for langue in ["fr", "en", "it"]:
        masque = langues == langue
        if not masque.any():
            continue
        vec, W, themes = _matrice(dico, langue)
        C = vec.transform(textes[masque].fillna("").astype(str))
        S = np.asarray(C @ W)
        idx = S.argmax(axis=1)
        sortie[masque] = np.where(S.max(axis=1) > 0, np.array(themes, dtype=object)[idx], AUCUN)
    return sortie


if __name__ == "__main__":
    d = charger_dictionnaire()
    print(d.groupby("theme").size().to_string())
    ex = pd.Series(["Le chômage et la croissance inquiètent", "The NHS and public health", "Unione europea e bilancio"])
    print(theme_dominant(ex, pd.Series(["assemblee", "uk_commons", "italia"]), d).tolist())
