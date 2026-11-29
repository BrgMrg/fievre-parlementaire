- Métrique : CCC de Lin (pas R²), sur les deux cibles.
- Pas de y_train : défi non supervisé.
- Prédictions dans [0, 1].
- Ignorer l'hypothèse de corrélation entre les familles I et E.

## Compléter l'Italie (site fievre-atlas)
Dans `data.json` v0.3.1, l'Italie n'a ni les paires Sénat/Italie et Congrès/Italie, ni profils, ni invariance :
- `compare/oaxaca.py` ne listait que 2 paires italiennes sur 4 (corrigé) ;
- `measure/validate.py` ne validait que `sample_x_test.csv`, sans Italie : `validation_icc.csv` n'avait aucune ligne `it`, donc l'export écartait tous les profils italiens (corrigé : échantillon italien ajouté) ;
- `measure/score_unsupervised.py` sautait `x_Italia.csv` en silence s'il manquait (il s'arrête maintenant avec un message ; `--sans-italie` pour l'ancien comportement) ;
- `compare/oaxaca.py` : clé de grappe robuste à pandas 3 (dates manquantes) et plus de double arrondi en mode `--paire`.

Fait le 28/11 au soir (data.json v0.4-proxy-nrc). Pour refaire, avec `data/` rempli : `./relancer_italie.sh v0.4-proxy-nrc`, relire `outputs/explications.json`, puis copier `outputs/data.json` dans le site.

## Site (GitHub Pages)
Le site est dans `docs/` (copie de `fievre-atlas`) : https://brgmrg.github.io/fievre-parlementaire/
- `python -m compare.export_json` écrit aussi `docs/data.json` : le site suit le programme sans copie à la main.
- Activation (une fois, par le propriétaire du dépôt) : Settings → Pages → « Deploy from a branch » → `main` / `docs` → Save.
- Sur un compte GitHub gratuit, Pages n'est disponible que si le dépôt est public.
