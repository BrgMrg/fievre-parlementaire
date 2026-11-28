# Codebook — Mesure rhétorique multilingue (pré-enregistrement)

Ce document fige les définitions des 10 marqueurs rhétoriques calculés directement dans la langue d'origine des discours (`fr`, `en`, `it`) par pondération TF-IDF et normalisation par rangs sur $[0, 3]$.

## Échelle de notation
- **0.0** : aucun terme du lexique ni indice structurel détecté dans le discours.
- **(0.0, 3.0]** : intensité relative au sein de la même langue, obtenue par classement des discours positifs ($3 \times \text{rang} / N_{\text{pos}}$). Les comparaisons de niveaux ne s'effectuent qu'au sein d'une même langue.

## Définition des 10 marqueurs
1. **`indignation`** : colère morale, scandale, outrage exprimé (*scandale, honte, inacceptable / scandal, shame, outrageous / scandalo, vergogna*).
2. **`attaque`** : attaque dirigée contre une personne ou un camp adverse (*mensonge, hypocrisie, trahison / lie, hypocrisy, betrayal / menzogna, ipocrisia*).
3. **`ironie`** : sarcasme, moquerie, antiphrase (*bien sûr, quelle surprise, soi-disant / of course, what a surprise, so-called / ovviamente, cosiddetto*).
4. **`alarme`** : peur, menace, catastrophe annoncée, urgence (*danger, menace, crise, effondrement / danger, threat, crisis, collapse / pericolo, minaccia, crisi*).
5. **`solennite`** : registre grave et cérémoniel, appel aux valeurs et aux institutions (*république, nation, histoire, constitution / republic, nation, history, constitution / repubblica, nazione, storia*).
6. **`empathie`** : compassion, référence à la souffrance ou à la précarité des personnes (*souffrance, familles, victimes, précarité / suffering, families, victims, hardship / sofferenza, famiglie, vittime*).
7. **`enthousiasme`** : fierté, espoir, célébration, progrès (*fierté, espoir, réussite, avenir / pride, hope, success, future / orgoglio, speranza, successo*).
8. **`exclamatif`** : interpellations directes et densité de ponctuation expressive (`!`, `?`).
9. **`appel_peuple`** : invocation du peuple, des citoyens ou des travailleurs contre les élites (*peuple, citoyens, contribuables, élites / people, citizens, taxpayers, elites / popolo, cittadini, lavoratori*).
10. **`technique`** : registre procédural, budgétaire ou juridique, combiné à la densité de chiffres (*article, amendement, budget, milliards / section, amendment, budget, billion / articolo, emendamento, bilancio*).
