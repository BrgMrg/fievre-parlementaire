# CORRECTIFS À LA FICHE COMMUNE — sam. 28/11, 14h45 (Bérenger)

> À coller dans ton LLM **après** la fiche commune. Ces points **remplacent** ce que dit la fiche.

## Faits vérifiés sur les données
- **Pas d'étiquettes dans le train : le défi est non supervisé.** Ni le train ni le test ne contiennent `valence_*` ou `arousal_*`.
- **Métrique : CCC de Lin**, moyenné sur les deux cibles. Il punit le biais de moyenne et le resserrement des prédictions. Les prédictions sont dans [0, 1].
- **Volumes :** train 869 896 (ids 0 → 869 895), **test 372 812** (ids 869 896 → 1 242 707, et non 65 532), Italie 438 394. Train et test sont **équilibrés** par parlement (217 474 et 93 203 par parlement) et couvrent **les mêmes périodes** : le découpage est aléatoire, pas temporel.
- **Périodes :** Assemblée 2007-2024, Sénat 1996-2026, Communes 1988-2019, Congrès 1994-2024, Italie 2006-2022.
- L'Italie n'a ni `id` ni `source`. Convention : `id = "it_" + numéro de ligne`, `source = "italia"`.
- `y_test_zero.csv` et `sample_x_test.csv` **ne sont pas dans `data/`** : à récupérer sur HFactory (Ayoub).
- `tache2/` est **vide**. Les thèmes passent par `compare/themes.py`.

## Ce qui est coupé
Folds, Ridge et LightGBM supervisés, Optuna, empilement, chaînage, matrice de transfert « score contre vérité ». `folds.csv` est abandonné.

## Nouveaux couloirs
- **Ayoub (Tâche 1, non supervisée) :** soumission 1 = `nrc_V_mean` et `nrc_A_mean` bornés à [0, 1]. Ensuite, une combinaison argumentée (familles `nrc_` et `ctx_`, pondération par `nrc_word_coverage`, correction de la traduction pour la France). On garde **peu de soumissions, chacune justifiée a priori** : ajuster sur le leaderboard reviendrait à reconstituer les étiquettes du test, ce qui est interdit. `scores.parquet` garde ses colonnes, avec `split` ∈ {`train`, `test`, `italia`} (**`train` remplace `train_oof`**). `run_task1.py` reste obligatoire.
- **Nassim :** les marqueurs par lexique (`codebook.py`), puis l'annotation Claude si on a le temps. **Test d'invariance à la place du transfert :** par parlement, la corrélation entre le score calculé sur la traduction (NRC) et le score natif (lexiques FR, EN, IT). `transfert.csv` devient `train, test, cible, variante, score, taux`, avec `train` = parlement, `test` = `natif` et `score` = corrélation (on garde le même fichier et on documente la convention).
- **Bérenger :** Oaxaca avec y = proxy (`--y nrc` maintenant, `--y scores` quand Ayoub livre). Les paires avec l'Italie deviennent possibles. Les chocs se calculent sur le même proxy.
- **Clément :** inchangé. `fievre-atlas` est vide : squelette en ligne en priorité.

## Ce que dit déjà l'audit (`outputs/audit.csv`, en écarts-types globaux)
- La France et l'Italie sont **plus dispersées** que les Communes et le Congrès dans toutes les familles, **y compris la famille de surface**, calculée sur le texte d'origine (écart-type d'environ 1,1 contre 0,7). Une partie de l'hétérogénéité est donc structurelle, pas seulement due à la traduction.
- `nrc_` : moyenne d'environ −0,1 pour la France contre +0,1 pour les Communes et le Congrès. Candidat de résultat, **à décomposer** (sujet, style, traduction) avant de le citer.
