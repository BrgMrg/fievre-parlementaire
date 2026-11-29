# Cinq parlements, une même fièvre ?

**Mesurer et comparer l'émotion parlementaire sans se perdre dans la traduction**
Hi!ckathon #7 · Hi! PARIS · « IA & démocratie » · équipe Ayoub, Bérenger, Clément, Nassim

Site : https://clement270.github.io/fievre-atlas/

## La question
À sujet égal, certains parlements sont-ils plus émotionnels que d'autres ? Et si oui, l'écart tient-il au contexte (institution, période, crise) ou à la façon de parler ?

Nous comparons cinq chambres : l'Assemblée nationale, le Sénat, la Chambre des communes, le Congrès des États-Unis et la Chambre des députés italienne (1,68 million de discours, de 1988 à 2026).

## Ce que nous montrons
1. **Les mesures fournies ne se comparent pas directement.** Elles sont calculées sur le texte natif pour le Royaume-Uni et les États-Unis, mais sur une traduction automatique vers l'anglais pour la France et l'Italie (`outputs/audit.csv`).
2. **À sujet égal, les écarts suivent les langues, pas les institutions.** Écart « de manière » de 0,37 à 0,63 σ entre le français et l'anglais, contre 0,07 à 0,08 σ entre deux chambres d'une même langue (`outputs/decomposition.csv`).
3. **Le contexte explique peu.** Sujet ≤ 0,03 σ, période ≤ 0,04 σ ; une seule crise sur neuf déplace significativement l'émotion d'un parlement (`outputs/chocs.csv`).
4. **Une mesure lue dans chaque langue** ne corrèle qu'à r ≤ 0,24 avec le lexique fourni (`outputs/invariance.csv`).

Recommandation : vérifier l'invariance d'une mesure avant toute comparaison internationale.

## Organisation du dépôt
| Dossier | Contenu |
|---|---|
| `task1/` | Tâche 1 : prédiction de la valence et de l'arousal (`run_task1.py`, inférence hors ligne) |
| `models/` | Modèles entraînés utilisés par `run_task1.py` |
| `measure/` | Mesure rhétorique native : codebook pré-enregistré, scores par langue, validation, invariance |
| `compare/` | Comparaisons : audit, thèmes, décomposition d'Oaxaca-Blinder, chocs, export pour le site |
| `common/` | Métriques (CCC de Lin) |
| `outputs/` | Résultats agrégés (aucune donnée individuelle) |
| `docs/` | Site web (GitHub Pages) |

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Les données du concours ne sont pas publiées : placer les fichiers fournis dans `data/` (`x_train_final.csv`, `x_test_final.csv`, `x_Italia.csv`, `sample_x_test.csv`, les deux dictionnaires `.xlsx`).

## Tâche 1 : inférence
```bash
python -m task1.run_task1 entrainer --train data/x_train_final.csv   # une fois : écrit models/kmeans_checkpoint.joblib
python -m task1.run_task1 predire --entree data/sample_x_test.csv --sortie outputs/predictions.csv
```
Sur CPU, sans réseau, en quelques secondes pour 10 000 discours.

## Tâche 2 : reproduire les comparaisons
```bash
python -m compare.audit
python -m compare.oaxaca
python -m compare.shocks --construire x_train_final.csv
python -m compare.shocks --construire x_test_final.csv
python -m compare.shocks --construire x_Italia.csv
python -m compare.shocks --analyser
python -m measure.score_unsupervised --sample
python -m measure.validate
python -m measure.invariance --sample
python -m measure.export_profils
python -m measure.completer_italie
python -m measure.plot_results
python -m compare.explications
python -m compare.export_json
```
La mesure native est calculée sur un échantillon d'environ 2 500 discours par parlement (`--sample`), l'Italie étant ajoutée sur un échantillon de même taille par `measure.completer_italie`.

## Éthique
Uniquement des agrégats par parlement, thème et période. Aucun résultat n'est attribué à une personne nommée. Les résultats sont expérimentaux.

## Licence
LGPL v3 (voir `LICENSE`). Code développé dans le cadre du concours « HI!CKATHON » organisé à la demande d'HEC Paris et de l'Institut Polytechnique de Paris, au sein du centre Hi! PARIS.
