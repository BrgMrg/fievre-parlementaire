# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Métriques. La métrique officielle est le CCC de Lin, moyenné sur valence et arousal."""
import numpy as np

CIBLES = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]


def ccc(y_true, y_pred) -> float:
    """Coefficient de concordance de Lin : 2·cov / (var_x + var_y + (μx − μy)²). Pénalise biais et écart d'échelle."""
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return float(2 * cov / (vx + vy + (mx - my) ** 2))


def pearson(y_true, y_pred) -> float:
    """Corrélation de Pearson (diagnostic : CCC ≤ |Pearson|, l'écart mesure le défaut de calibration)."""
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    return float(np.corrcoef(x, y)[0, 1])


def rmse(y_true, y_pred) -> float:
    """Racine de l'erreur quadratique moyenne."""
    d = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.nanmean(d * d)))


def score(y_true_df, y_pred_df) -> float:
    """Score officiel : moyenne des CCC sur les deux cibles (DataFrames alignés, mêmes colonnes CIBLES)."""
    return float(np.mean([ccc(y_true_df[c], y_pred_df[c]) for c in CIBLES]))


def recaler(pred, mu_cible: float, sd_cible: float):
    """Recale moyenne et écart-type d'une prédiction (le CCC punit les prédictions trop resserrées), puis borne à [0, 1]."""
    p = np.asarray(pred, dtype=np.float64)
    z = (p - p.mean()) / (p.std() + 1e-12)
    return np.clip(mu_cible + sd_cible * z, 0.0, 1.0)


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    a = rng.normal(0.5, 0.1, 1000)
    print("CCC identique :", round(ccc(a, a), 3), "| CCC resserré ×0.5 :", round(ccc(a, 0.5 + 0.5 * (a - 0.5)), 3))
