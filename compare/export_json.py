# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Assemble outputs/data.json pour le site (fievre-atlas), au schéma de la fiche (section 4).

Uniquement des agrégats : aucun texte, aucun identifiant de discours, aucun nom de personne.
Lit ce qui existe dans outputs/ ; un fichier absent donne une liste vide (le site affiche « indisponible »).
Valeurs arrondies à 3 décimales, NaN → null, fichier < 2 Mo.

Lancement depuis la racine : python -m compare.export_json [--version v1]
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

OUT = Path("outputs")
MAX_OCTETS = 2_000_000
COUVERTURE_MIN = 0.05

PARLEMENTS = [
    {"id": "assemblee", "nom": "Assemblée nationale", "pays": "France", "langue": "fr", "periode": "2007–2024"},
    {"id": "senat", "nom": "Sénat", "pays": "France", "langue": "fr", "periode": "1996–2026"},
    {"id": "uk_commons", "nom": "Chambre des communes", "pays": "Royaume-Uni", "langue": "en", "periode": "1988–2019"},
    {"id": "us_congress", "nom": "Congrès des États-Unis", "pays": "États-Unis", "langue": "en", "periode": "1994–2024"},
    {"id": "italia", "nom": "Chambre des députés", "pays": "Italie", "langue": "it", "periode": "2006–2022"},
]
MARQUEURS = ["indignation", "attaque", "ironie", "alarme", "solennite", "empathie",
             "enthousiasme", "exclamatif", "appel_peuple", "technique"]


def propre(v):
    """Arrondit à 3 décimales et remplace NaN/inf par None, récursivement."""
    if isinstance(v, dict):
        return {k: propre(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [propre(x) for x in v]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return None if not math.isfinite(v) else round(v, 3)
    return v


def lire(nom: str) -> pd.DataFrame | None:
    """Lit un fichier de outputs/ s'il existe (csv ou parquet), sinon None."""
    p = OUT / nom
    if not p.exists():
        print(f"  absent : {p} → liste vide")
        return None
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def bloc_decomposition() -> list:
    """Décomposition z-scorée (une ligne par paire × cible), cible renommée en 'valence' / 'arousal'."""
    d = lire("decomposition.csv")
    if d is None:
        return []
    d = d[d["cible"].str.contains("_z")].copy()
    d["cible"] = d["cible"].str.split("_").str[0]
    return [{"a": r.a, "b": r.b, "cible": r.cible, "ecart": r.ecart, "composition": r.composition, "style": r.style,
             "detail": {"themes": r.detail_themes, "longueur": r.detail_longueur, "structure": r.detail_structure},
             "ic": [r.ic_bas, r.ic_haut]} for r in d.itertuples()]


def bloc_chocs() -> tuple[list, list]:
    """Chocs (cible arousal, contrat chocs.csv) et courbes de réponse hebdomadaires correspondantes."""
    c = lire("chocs.csv")
    chocs = [] if c is None else c[["choc", "source", "t_demi", "cliquet", "contagion", "q"]].to_dict("records")
    det = lire("chocs_detail.csv")
    if det is not None and chocs:  # persistant : φ à sa borne (pas de retour visible en 26 semaines) → demi-vie non chiffrée
        phi = det[det["cible"] == "arousal"].set_index(["choc", "source"])["phi"]
        for x in chocs:
            f = phi.get((x["choc"], x["source"]), float("nan"))
            x["persistant"] = bool(x["t_demi"] == x["t_demi"] and f >= 0.979)
            if x["persistant"]:
                x["t_demi"] = None
    rep = lire("chocs_reponses.csv")
    reponses = [] if rep is None else rep[rep["cible"] == "arousal"][["choc", "source", "k", "y"]].to_dict("records")
    return chocs, reponses


def bloc_audit() -> list:
    """Audit de comparabilité famille × source."""
    a = lire("audit.csv")
    return [] if a is None else a[["famille", "source", "part_zeros", "langue_de_calcul", "moyenne", "ecart_type"]].to_dict("records")


def bloc_transfert() -> list:
    """Transfert / invariance (Nassim) si disponible."""
    t = lire("transfert.csv")
    if t is None:
        return []
    cols = [c for c in ["train", "test", "cible", "variante", "taux", "score"] if c in t.columns]
    return t[cols].to_dict("records")


def bloc_profils() -> list:
    """Profil rhétorique moyen par parlement (Nassim) : outputs/profils.csv, sinon marqueurs.parquet.

    Les marqueurs sont normalisés par rangs DANS chaque langue : le champ 'langue' permet au site de ne
    comparer deux profils que s'ils sont de même langue.
    """
    langue = {p["id"]: p["langue"] for p in PARLEMENTS}
    p = lire("profils.csv")
    if p is None:
        m = lire("marqueurs.parquet")
        if m is None:
            return []
        cols = [c for c in MARQUEURS if c in m.columns]
        p = m.groupby("source")[cols].mean().reset_index().melt(id_vars="source", var_name="marqueur", value_name="valeur")
    p = p.assign(langue=p["source"].map(langue))
    icc = lire("validation_icc.csv")
    if icc is not None:  # même règle que l'article (III.2) : ICC ≥ 0,50 et couverture ≥ 5 %
        ok = icc[(icc["icc_2_1"] >= 0.50) & (icc["couverture_non_nulle"] >= COUVERTURE_MIN)]
        retenus = set(zip(ok["lang"], ok["marqueur"]))
        avant = len(p)
        p = p[[(l, m) in retenus for l, m in zip(p["langue"], p["marqueur"])]]
        print(f"  profils : {len(p)}/{avant} lignes gardées (marqueurs validés dans leur langue)")
    return [{"source": r.source, "marqueur": r.marqueur, "valeur": float(r.valeur), "langue": r.langue}
            for r in p.itertuples()]


def bloc_invariance() -> list:
    """Validité convergente (Nassim) : corrélation, par parlement, entre marqueurs natifs et score NRC fourni."""
    inv = lire("invariance.csv")
    if inv is None:
        return []
    inv = inv.rename(columns={"pearson_r": "r", "spearman_rho": "rho"})
    cols = [c for c in ["source", "mesure_native", "mesure_traduite", "r", "rho", "n_discours"] if c in inv.columns]
    return inv[cols].to_dict("records")


def bloc_explications() -> list:
    """Explications pré-calculées (relues par un humain) si outputs/explications.json existe."""
    p = OUT / "explications.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def chiffres_provisoires(decomp: list, chocs: list) -> list:
    """Trois chiffres clés PROVISOIRES (FR + EN) calculés depuis les sorties ; les officiels viennent de chiffres_cles.md au gel."""
    out = []
    v = [d for d in decomp if d["cible"] == "valence"]
    meme = {("assemblee", "senat"), ("uk_commons", "us_congress")}
    langue = {p["id"]: p["langue"] for p in PARLEMENTS}
    m_meme = [abs(d["ecart"]) for d in v if (d["a"], d["b"]) in meme]
    m_mixte = [abs(d["ecart"]) for d in v if langue[d["a"]] != langue[d["b"]] and "italia" not in (d["a"], d["b"])]
    if m_meme and m_mixte:
        out.append({"libelle": "fois plus d'écart de valence entre deux parlements de langues différentes qu'entre deux parlements de même langue",
                    "libelle_en": "times more valence gap between parliaments of different languages than within the same language",
                    "valeur": sum(m_mixte) / len(m_mixte) / (sum(m_meme) / len(m_meme)), "unite": "×"})
    cs = [d for d in v if (d["a"], d["b"]) == ("us_congress", "senat")]
    if cs:
        out.append({"libelle": "d'écart de valence entre le Congrès et le Sénat : il vient de la manière de parler, pas du sujet",
                    "libelle_en": "valence gap between the US Congress and the French Senate: it comes from how they speak, not what they discuss",
                    "valeur": cs[0]["ecart"], "unite": "σ"})
    sig = [c for c in chocs if isinstance(c.get("q"), float) and c["q"] < 0.10]
    out.append({"libelle": f"seul couple crise × parlement sur {len(chocs)} où l'intensité émotionnelle bouge significativement",
                "libelle_en": f"only crisis × parliament pair out of {len(chocs)} where emotional intensity moves significantly",
                "valeur": len(sig), "unite": ""})
    return out


def main() -> None:
    """Assemble et écrit outputs/data.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0-proxy-nrc")
    args = ap.parse_args()

    decomp = bloc_decomposition()
    chocs, reponses = bloc_chocs()
    data = {
        "meta": {"version_scores": args.version, "genere_le": datetime.now().strftime("%Y-%m-%dT%H:%M"),
                 "statut": "provisoire — chiffres officiels au gel (dim. 12h30)",
                 "statut_en": "provisional — official figures frozen on Sunday 12:30",
                 "cible": "proxy NRC z-scoré (défi non supervisé)"},
        "chiffres_cles": chiffres_provisoires(decomp, chocs),
        "parlements": [dict(p, etiquete=False) for p in PARLEMENTS],
        "audit": bloc_audit(),
        "transfert": bloc_transfert(),
        "decomposition": decomp,
        "profils": bloc_profils(),
        "invariance": bloc_invariance(),
        "chocs": chocs,
        "reponses": reponses,
        "explications": bloc_explications(),
    }
    texte = json.dumps(propre(data), ensure_ascii=False, separators=(",", ":"))
    assert len(texte.encode()) < MAX_OCTETS, "data.json dépasse 2 Mo"
    (OUT / "data.json").write_text(texte, encoding="utf-8")
    print(f"Écrit : outputs/data.json ({len(texte.encode()) / 1000:.0f} Ko)")
    site = Path("docs")
    if site.is_dir():  # le site (GitHub Pages, dossier docs/) lit la même version
        (site / "data.json").write_text(texte, encoding="utf-8")
        print("Écrit : docs/data.json (site)")
    for k, v in data.items():
        if isinstance(v, list):
            print(f"  {k:14s} {len(v)} éléments")
    for c in data["chiffres_cles"]:
        print("  chiffre clé :", propre(c))


if __name__ == "__main__":
    main()
