# Chiffres clés — gel dim. 29/11 12h30

> Source unique des chiffres pour l'article, le livre blanc, le site et le pitch. Format : `valeur | phrase prête à citer | fichier source | heure`.
> Tous les écarts sont en écarts-types (σ) du proxy NRC z-scoré (défi non supervisé). Résultats agrégés et expérimentaux.

## Données
1 681 102 | Le corpus compte 1 681 102 discours : 869 896 (train), 372 812 (test) et 438 394 pour l'Italie. | data/ (comptage audit) | 2026-11-29 12:05
5 parlements | Assemblée nationale (2007-2024), Sénat (1996-2026), Chambre des communes (1988-2019), Congrès des États-Unis (1994-2024), Chambre des députés italienne (2006-2022). | outputs/data.json (parlements) | 2026-11-29 12:05

## Audit (constat 1)
1,6× | Sur les mesures de surface, calculées sur le texte d'origine, la France et l'Italie sont 1,6 fois plus dispersées que le Royaume-Uni et les États-Unis : une partie de l'hétérogénéité est structurelle. | outputs/audit.csv (famille A_surface, ecart_type) | 2026-11-29 12:05
traduction / natif | Les familles NRC, GloVe, en_ et ctx_ sont calculées sur une traduction anglaise pour la France et l'Italie, sur le texte natif pour le Royaume-Uni et les États-Unis. | outputs/audit.csv (langue_de_calcul) | 2026-11-29 12:05

## Sujet ou manière (constat 2)
3,8× | L'écart de valence entre deux parlements de langues différentes est en moyenne 3,8 fois plus grand qu'entre deux parlements de même langue. | outputs/decomposition.csv (valence_z, 4 paires FR/EN contre 2 paires témoins) | 2026-11-29 12:05
0,31 σ | Entre les Communes et l'Assemblée, l'écart de valence est de 0,31 σ : le sujet ne l'explique pas (−0,05 σ), tout vient de la manière (+0,37 σ, IC 95 % [0,35 ; 0,38]). | outputs/decomposition.csv | 2026-11-29 12:05
0,23 σ | En arousal, l'écart Communes − Assemblée est de 0,23 σ : 27 % viennent du sujet, 73 % de la manière. | outputs/decomposition.csv (arousal_z) | 2026-11-29 12:05
0,54 σ | Le plus grand écart de valence oppose le Congrès au Sénat (0,54 σ), et il vient de la manière de parler (+0,63 σ), pas du sujet (−0,09 σ). | outputs/decomposition.csv | 2026-11-29 12:05
0,11 σ | Au sein du français, l'écart de valence Assemblée − Sénat n'est que de 0,11 σ, dont 27 % liés au sujet. | outputs/decomposition.csv | 2026-11-29 12:05
0,12 σ | Au sein de l'anglais, l'écart de valence Communes − Congrès est de 0,12 σ, dont 43 % liés au sujet. | outputs/decomposition.csv | 2026-11-29 12:05

≤ 0,04 σ | À sujet égal, la période (année, mois) ne pèse jamais plus de 0,04 σ dans l'écart entre deux parlements, et les thèmes jamais plus de 0,03 σ. | outputs/decomposition_detail.csv (detail_temps, detail_themes) | 2026-11-29 12:15
0,07–0,08 σ | À sujet égal, deux chambres d'une même langue ne diffèrent que de 0,07 à 0,08 σ en valence, contre 0,37 à 0,63 σ entre le français et l'anglais. | outputs/decomposition.csv (style, valence_z) | 2026-11-29 12:15

## La traduction n'explique pas tout (constat 3)
0,02 σ | L'Italie, mesurée elle aussi sur traduction, a une valence quasi identique à celle des Communes (écart de 0,02 σ), alors que l'Assemblée s'en écarte de 0,31 σ. | outputs/decomposition.csv | 2026-11-29 12:05

## Mesure native (constat 4)
r ≤ 0,24 | Nos marqueurs lus en langue d'origine et le score NRC fourni ne captent pas la même chose : corrélation au plus de 0,24, dans tous les parlements. | outputs/invariance.csv | 2026-11-29 12:05
r = 0,03 | Même aux Communes, sans aucune traduction, la corrélation n'est que de 0,03 en arousal. | outputs/invariance.csv | 2026-11-29 12:05
0,73–0,99 | Les 8 marqueurs retenus sont stables au lexique (ICC de 0,73 à 0,99) ; « attaque » en français (ICC 0,499) est retiré. | outputs/validation_icc.csv | 2026-11-29 12:05
n ≈ 2 500 | La validation de la mesure native porte sur environ 2 500 discours par parlement. | outputs/invariance.csv (n_discours) | 2026-11-29 12:05

## Un même choc (constat 5)
1 sur 9 | Sur 9 couples crise × parlement (COVID, Lehman), un seul montre un effet significatif sur l'intensité émotionnelle après correction de Benjamini-Hochberg. | outputs/chocs.csv | 2026-11-29 12:05
−0,20 σ | Avec le COVID, l'arousal de l'Assemblée baisse de 0,20 σ (q = 0,018 ; placebo un an plus tôt : 0,00), sans retour en 26 semaines. | outputs/chocs_detail.csv | 2026-11-29 12:05

## Tâche 1
0,44 | CCC de 0,44 en valence sur le leaderboard (Ridge TF-IDF sur pseudo-étiquette NRC + négation et cadrage natif, recalé). | HFactory, Test Submission 16 (tentative16_valence.csv, 29/11 11:33) | 2026-11-29 13:20
0,29 | CCC de 0,29 en arousal sur le leaderboard (Ridge élève, recalé). | HFactory, soumission arousal de Nassim [nom du fichier à compléter] | 2026-11-29 13:20
0,27 → 0,41 | Le recalage seul (moyenne et écart-type de la cible estimés par sondes du leaderboard, procédure confirmée avec le mentor) fait passer le NRC valence de 0,27 à 0,41. | HFactory (Clément) | 2026-11-29 13:20
0,04 / 0,06 / 0,17 | Sans recalage, les approches par regroupement ou lissage s'effondrent (CCC de 0,04, 0,06 et 0,17 en valence) : le CCC punit le resserrement des prédictions. | outputs/leaderboard_log.csv (lignes 2 à 4) | 2026-11-29 13:20

## Méthode
50 000 | Décomposition sur 50 000 discours par parlement, IC à 95 % par 200 tirages bootstrap par grappes de séances. | compare/oaxaca.py | 2026-11-29 12:05
