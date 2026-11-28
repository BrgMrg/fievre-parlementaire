#!/usr/bin/env bash
# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
#
# Complète l'Italie dans outputs/data.json (à lancer depuis la racine, avec data/ rempli) :
#   1. Face-à-face : paires Sénat/Italie et Congrès/Italie (+ leurs explications)
#   2. Profils rhétoriques et invariance de l'Italie (marqueurs en italien)
#   3. Nouvel export data.json, à copier ensuite dans fievre-atlas/data.json
set -euo pipefail
VERSION="${1:-v0.4-proxy-nrc}"

for f in data/x_train_final.csv data/x_test_final.csv data/x_Italia.csv data/sample_x_test.csv; do
  [ -f "$f" ] || { echo "Manquant : $f (à récupérer sur HFactory)"; exit 1; }
done

echo "== 1/3 Décomposition des deux paires italiennes manquantes"
python -m compare.oaxaca --paire senat,italia
python -m compare.oaxaca --paire us_congress,italia
python -m compare.explications   # à relire par un humain avant publication

echo "== 2/3 Marqueurs, validation, profils et invariance (avec l'italien)"
python -m measure.score_unsupervised
python -m measure.validate
python -m measure.export_profils
python -m measure.invariance

echo "== 3/3 Export"
python -m compare.export_json --version "$VERSION"
python - <<'PY'
import json
d = json.load(open("outputs/data.json", encoding="utf-8"))
paires = {frozenset((x["a"], x["b"])) for x in d["decomposition"]}
print("paires :", len(paires), "/ 10")
for k in ("profils", "invariance"):
    print(k, ":", sorted({x["source"] for x in d[k]}))
PY
echo "Ensuite : relire outputs/explications.json, puis copier outputs/data.json dans fievre-atlas/data.json."
