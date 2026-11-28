# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

"""Codebook multilingue (FR, EN, IT) pour le scoring non supervisé des 10 marqueurs rhétoriques."""

SEED = 2026

MARQUEURS = [
    "indignation",
    "attaque",
    "ironie",
    "alarme",
    "solennite",
    "empathie",
    "enthousiasme",
    "exclamatif",
    "appel_peuple",
    "technique",
]

# Mapping entre la colonne 'source' des données et la langue du texte original
SOURCE_TO_LANG = {
    "assemblee": "fr",
    "senat": "fr",
    "uk_commons": "en",
    "us_congress": "en",
    "italia": "it",
}

# Dictionnaire de termes caractéristiques par marqueur et par langue
LEXIQUES = {
    "indignation": {
        "fr": ["scandale", "scandaleux", "honte", "honteux", "indigne", "inacceptable", "outrage", "intolerable", "revoltant", "mepris"],
        "en": ["scandal", "scandalous", "shame", "shameful", "disgrace", "disgraceful", "outrage", "outrageous", "unacceptable", "intolerable"],
        "it": ["scandalo", "scandaloso", "vergogna", "vergognoso", "indegno", "inaccettabile", "oltraggio", "intollerabile", "disprezzo"],
    },
    "attaque": {
        "fr": ["mensonge", "menteur", "hypocrisie", "hypocrite", "incompetence", "incompetent", "trahison", "faillite", "responsable", "coupable"],
        "en": ["lie", "lies", "liar", "hypocrisy", "hypocritical", "incompetence", "incompetent", "betrayal", "failure", "guilty"],
        "it": ["menzogna", "bugia", "ipocrisia", "ipocrita", "incompetenza", "incompetente", "tradimento", "fallimento", "colpevole"],
    },
    "ironie": {
        "fr": ["bien sur", "evidemment", "quelle surprise", "felicitations", "bravo", "pretendu", "soi-disant", "miracle", "curieusement"],
        "en": ["of course", "obviously", "what a surprise", "congratulations", "so-called", "allegedly", "miracle", "curiously", "ironically"],
        "it": ["ovviamente", "che sorpresa", "complimenti", "bravi", "cosiddetto", "presunto", "miracolo", "curiosamente", "ironia"],
    },
    "alarme": {
        "fr": ["danger", "menace", "catastrophe", "urgence", "urgent", "crise", "effondrement", "peril", "alerte", "gravite"],
        "en": ["danger", "threat", "catastrophe", "emergency", "urgent", "crisis", "collapse", "peril", "warning", "alarming"],
        "it": ["pericolo", "minaccia", "catastrofe", "emergenza", "urgente", "crisi", "crollo", "allarme", "gravita"],
    },
    "solennite": {
        "fr": ["republique", "nation", "patrie", "histoire", "valeurs", "honneur", "dignite", "constitution", "democratie", "liberte"],
        "en": ["republic", "nation", "homeland", "history", "values", "honor", "dignity", "constitution", "democracy", "freedom"],
        "it": ["repubblica", "nazione", "patria", "storia", "valori", "onore", "dignita", "costituzione", "democrazia", "liberta"],
    },
    "empathie": {
        "fr": ["souffrance", "douleur", "familles", "victimes", "detresse", "pauvrete", "precarite", "solidarite", "soutien", "humain"],
        "en": ["suffering", "pain", "families", "victims", "distress", "poverty", "hardship", "solidarity", "support", "compassion"],
        "it": ["sofferenza", "dolore", "famiglie", "vittime", "disagio", "poverta", "precarieta", "solidarieta", "sostegno", "umano"],
    },
    "enthousiasme": {
        "fr": ["fierte", "fier", "espoir", "reussite", "succes", "progres", "avenir", "ambition", "victoire", "excellence"],
        "en": ["pride", "proud", "hope", "success", "achievement", "progress", "future", "ambition", "victory", "excellence"],
        "it": ["orgoglio", "orgoglioso", "speranza", "successo", "progresso", "futuro", "ambizione", "vittoria", "eccellenza"],
    },
    "exclamatif": {
        "fr": ["monsieur le ministre", "madame la ministre", "monsieur le president", "ecoutez", "regardez", "assez", "jamais", "toujours"],
        "en": ["mr speaker", "madam speaker", "mr president", "listen", "look", "enough", "never", "shame on"],
        "it": ["signor presidente", "signor ministro", "ascoltate", "guardate", "basta", "mai", "sempre"],
    },
    "appel_peuple": {
        "fr": ["peuple", "citoyens", "francais", "contribuables", "travailleurs", "classes moyennes", "elites", "oligarchie", "quotidien"],
        "en": ["people", "citizens", "taxpayers", "workers", "working families", "ordinary", "elites", "establishment", "everyday"],
        "it": ["popolo", "cittadini", "italiani", "contribuenti", "lavoratori", "famiglie", "elite", "casta", "quotidiano"],
    },
    "technique": {
        "fr": ["article", "alinea", "amendement", "decret", "budget", "milliards", "millions", "pourcentage", "commission", "rapport"],
        "en": ["section", "clause", "amendment", "bill", "budget", "billion", "million", "percentage", "committee", "report"],
        "it": ["articolo", "comma", "emendamento", "decreto", "bilancio", "miliardi", "milioni", "percentuale", "commissione", "relazione"],
    },
}


def get_seed_terms(marqueur: str, lang: str) -> list[str]:
    """Retourne la liste des termes de référence pour un marqueur et une langue donnés."""
    if marqueur not in LEXIQUES:
        raise ValueError(f"Marqueur inconnu : {marqueur}")
    if lang not in LEXIQUES[marqueur]:
        raise ValueError(f"Langue non supportée : {lang}")
    return LEXIQUES[marqueur][lang]


if __name__ == "__main__":
    print(f"Codebook chargé : {len(MARQUEURS)} marqueurs prêts (SEED={SEED}).")