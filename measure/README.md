# Module `measure/` — Mesure rhétorique multilingue et validité convergente

Ce module construit une mesure rhétorique non supervisée dans la langue d'origine des discours (`fr`, `en`, `it`), sans modèle pré-entraîné ni API externe.

## Fichiers
- `codebook.md` / `codebook.py` : pré-enregistrement des 10 marqueurs rhétoriques et des lexiques multilingues (`SEED = 2026`).
- `score_unsupervised.py` : calcul TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`) combiné aux indices de surface (densité de `!`/`?` pour `exclamatif`, proportion de chiffres pour `technique`) et normalisation par rangs sur $[0, 3]$ **au sein de chaque langue**.
- `validate.py` : test de stabilité au lexique par sous-échantillonnage aléatoire de 20 % des termes (5 tirages, $\text{ICC}(2,1)$) et export d'un échantillon de contrôle.
- `invariance.py` : évaluation de la validité convergente (corrélations de Pearson $r$ et Spearman $\rho$) entre les scores natifs et les mesures NRC fournies par parlement.
- `export_profils.py` : agrégation des profils moyens par parlement (`outputs/profils.csv`).
- `plot_results.py` : génération de la figure récapitulative en 200 dpi (`outputs/fig_mesure_comparaison.png`).
