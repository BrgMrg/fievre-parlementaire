# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Tâche 1 — K-Means enrichi : prédiction de la valence et de l'arousal.

Tout se lit et s'écrit directement dans Google Drive (dossier « Articles Hackathon »),
rien à télécharger sur l'ordinateur. Dans Colab, une cellule par étape :

  1) une seule fois, avant l'examen : on apprend sur le train et on sauvegarde le modèle
       %run "/content/drive/MyDrive/Articles Hackathon /kmeans_tache1.py" entrainer
     → écrit models/kmeans_checkpoint.joblib dans le dossier Drive

  Depuis le dépôt (sur un ordinateur) :
       python -m task1.run_task1 entrainer --train data/x_train_final.csv
       python -m task1.run_task1 predire --entree data/sample_x_test.csv

  2) à l'examen : on charge le modèle et on prédit sur les 10 000 premières lignes
       %run "/content/drive/MyDrive/Articles Hackathon /kmeans_tache1.py" predire
     → écrit predictions.csv dans le dossier Drive
     (pour un autre fichier : ajouter  --entree "chemin/du/fichier.csv")
"""
import argparse
import glob
import html
import os
import re
import time
import unicodedata
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Réglages
# ---------------------------------------------------------------------------
SEED = 42
N_TRAIN = 300_000            # discours du train utilisés (pour tenir en mémoire)
K = 4                        # nombre de groupes du K-Means
TEMPERATURE = 1.0
POIDS_FAMILLES = {"A": 0.45, "B": 1.50, "D": 0.60, "E": 0.80, "F": 0.65, "G": 0.65, "H": 1.50, "I": 0.65}
ECHELLE = {"valence": (0.485, 0.083), "arousal": (0.520, 0.075)}
# Dossier Google Drive où sont les données ; le modèle et les prédictions y sont aussi écrits.
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir("/content/drive/MyDrive/Articles Hackathon /"):
    DOSSIER_DEFAUT = "/content/drive/MyDrive/Articles Hackathon /"   # Colab : directement dans le Drive
else:
    DOSSIER_DEFAUT = RACINE_DEPOT                                     # ordinateur : le dossier du dépôt
DOSSIER = os.environ.get("DOSSIER_DONNEES", DOSSIER_DEFAUT)
CHECKPOINT = os.path.join(DOSSIER, "models", "kmeans_checkpoint.joblib")


def monter_drive():
    """Dans Colab, connecte Google Drive s'il ne l'est pas encore."""
    if os.path.isdir("/content/drive/MyDrive"):
        return
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        pass  # pas dans Colab : on lit les fichiers sur place


def trouver(motif):
    """Cherche un fichier dans le dossier de données (ou dans tout le Drive)."""
    for racine in [DOSSIER, "/content/drive/MyDrive/", "/content/", "."]:
        r = sorted(glob.glob(os.path.join(racine, "**", motif), recursive=True))
        if r:
            return r[0]
    raise FileNotFoundError(f"Introuvable : {motif} (mets-le dans {DOSSIER})")

# Famille A : mesures de style écrites à la main
A = ['log_n_characters', 'log_n_tokens', 'log_n_words', 'log_n_sentences', 'mean_word_length', 'std_word_length',
     'median_word_length', 'max_word_length', 'mean_words_per_sentence', 'std_words_per_sentence', 'type_token_ratio',
     'hapax_type_fraction', 'uppercase_word_fraction', 'numeric_token_fraction', 'question_density',
     'exclamation_density', 'ellipsis_density', 'period_density', 'comma_density', 'semicolon_density',
     'colon_density', 'dash_density', 'quotation_density', 'parenthesis_density', 'repeated_punctuation_density',
     'question_present', 'exclamation_present', 'interruption_cue_present', 'negation_word_fraction']


# ---------------------------------------------------------------------------
# 2. Chargement
# ---------------------------------------------------------------------------
def charger(chemin, n=None):
    """Lit un CSV ; si n est donné, garde un échantillon aléatoire d'environ n lignes."""
    morceaux = []
    rng = np.random.default_rng(SEED)
    for df in pd.read_csv(chemin, chunksize=200_000, low_memory=False):
        if n is not None:
            df = df.sample(frac=min(1.0, n / 869_896), random_state=int(rng.integers(1e9)))
        num = df.select_dtypes("number").columns.drop("id", errors="ignore")
        df[num] = df[num].astype("float32")
        morceaux.append(df)
    return pd.concat(morceaux, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Familles de mesures (par préfixe)
# ---------------------------------------------------------------------------
def trouver_familles(colonnes):
    return {
        "A": [c for c in A if c in colonnes],
        "B": [c for c in colonnes if c.startswith("nrc_")],
        "D": [c for c in colonnes if c.startswith("glove_mean_")],
        "F": [c for c in colonnes if c.startswith("native_")],
        "G": [c for c in colonnes if c.startswith("en_")],
        "H": [c for c in colonnes if c.startswith("ctx_")],
    }


# ---------------------------------------------------------------------------
# 4. Texte → familles E (mots) et I (caractères) par TF-IDF + SVD
# ---------------------------------------------------------------------------
def nettoyer(t):
    """Nettoyage léger : unicode, apostrophes, URL, espaces (on garde négations et ponctuation)."""
    t = unicodedata.normalize("NFKC", html.unescape(str(t)))
    t = t.replace("’", "'").replace("‘", "'")
    t = re.sub(r"https?://\S+|www\.\S+", " URL ", t)
    return re.sub(r"\s+", " ", t).strip()


def apprendre_tfidf_svd(textes, vect, n_comp):
    """Apprend TF-IDF + SVD sur 20 000 discours du train."""
    echantillon = textes.sample(min(20_000, len(textes)), random_state=SEED)
    svd = TruncatedSVD(n_components=n_comp, n_iter=3, random_state=SEED).fit(vect.fit_transform(echantillon))
    return vect, svd


def appliquer_tfidf_svd(textes, vect, svd, prefixe):
    """Transforme des textes par lots de 5 000 (pour la mémoire)."""
    blocs = [svd.transform(vect.transform(textes.iloc[i:i + 5000])) for i in range(0, len(textes), 5000)]
    noms = [f"{prefixe}_{i:02d}" for i in range(svd.n_components)]
    return pd.DataFrame(np.vstack(blocs).astype("float32"), columns=noms, index=textes.index)


def ajouter_texte(df, modele):
    """Ajoute au tableau les colonnes de texte (mot_00..07 et car_00..03)."""
    textes = df["clean_text"].fillna("").map(nettoyer)
    E = appliquer_tfidf_svd(textes, *modele["texte_mots"], "mot")
    I = appliquer_tfidf_svd(textes, *modele["texte_caracteres"], "car")
    return pd.concat([df, E, I], axis=1)


# ---------------------------------------------------------------------------
# 5. Matrice pondérée par famille (bornage, médiane, standardisation, poids)
# ---------------------------------------------------------------------------
def apprendre_matrice(X_train, familles, poids):
    """Pour chaque famille : bornes 0,5-99,5 %, médiane des trous, standardisation, poids."""
    reglages = []
    for f in poids:
        cols = [c for c in familles[f] if X_train[c].notna().mean() >= 0.7 and X_train[c].nunique() > 1]
        if not cols:
            continue
        tr = X_train[cols]
        bas, haut = tr.quantile(0.005), tr.quantile(0.995)
        tr = tr.clip(bas, haut, axis=1)
        imp = SimpleImputer(strategy="median").fit(tr)
        sc = StandardScaler().fit(imp.transform(tr))
        facteur = poids[f] / np.sqrt(len(cols))
        reglages.append((cols, bas, haut, imp, sc, facteur))
    return reglages


def appliquer_matrice(df, reglages):
    parts = []
    for cols, bas, haut, imp, sc, facteur in reglages:
        x = df.reindex(columns=cols).clip(bas, haut, axis=1)
        parts.append(sc.transform(imp.transform(x)) * facteur)
    return np.hstack(parts).astype("float32")


# ---------------------------------------------------------------------------
# 6. K-Means et prédictions « souples » ancrées sur le NRC
# ---------------------------------------------------------------------------
def recaler(x, cible):
    """Donne à x la moyenne et l'écart-type estimés de la cible, borné à [0, 1]."""
    mu, sd = ECHELLE[cible]
    return np.clip(mu + sd * (x - x.mean()) / x.std(), 0, 1).astype("float32")


def entrainer(chemin_train):
    debut = time.time()
    X_train = charger(chemin_train, N_TRAIN)
    print("train :", X_train.shape)

    familles = trouver_familles(X_train.columns)
    textes = X_train["clean_text"].fillna("").map(nettoyer)
    modele = {
        "texte_mots": apprendre_tfidf_svd(
            textes, TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=3, sublinear_tf=True), 8),
        "texte_caracteres": apprendre_tfidf_svd(
            textes, TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=2000, min_df=5,
                                    sublinear_tf=True), 4),
    }
    X_train = ajouter_texte(X_train, modele)
    familles["E"] = [f"mot_{i:02d}" for i in range(8)]
    familles["I"] = [f"car_{i:02d}" for i in range(4)]

    modele["matrice"] = apprendre_matrice(X_train, familles, POIDS_FAMILLES)
    M_train = appliquer_matrice(X_train, modele["matrice"])

    km = MiniBatchKMeans(n_clusters=K, batch_size=4096, n_init=5, random_state=SEED).fit(M_train)
    groupes = km.predict(M_train)
    centres = X_train.assign(g=groupes).groupby("g")[["nrc_V_mean", "nrc_A_mean"]].mean().reindex(range(K))
    modele["kmeans"] = km
    modele["centres"] = centres

    # utile pour l'article : les groupes séparent-ils surtout les parlements ?
    if "source" in X_train.columns:
        print(pd.crosstab(pd.Series(groupes, name="groupe"), X_train["source"], normalize="index").round(3))

    os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
    joblib.dump(modele, CHECKPOINT)
    print(f"Modèle sauvegardé : {CHECKPOINT} ({time.time() - debut:.0f} s)")


def predire(chemin_entree, chemin_sortie):
    debut = time.time()
    modele = joblib.load(CHECKPOINT)

    df = pd.read_csv(chemin_entree, nrows=10000)          # consigne : 10 000 premières lignes
    df = ajouter_texte(df, modele)
    M = appliquer_matrice(df, modele["matrice"])

    # chaque discours = mélange des moyennes NRC des groupes (plus le groupe est proche, plus il compte)
    d = -modele["kmeans"].transform(M) / TEMPERATURE
    w = np.exp(d - d.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    valence = w @ modele["centres"]["nrc_V_mean"].to_numpy()
    arousal = w @ modele["centres"]["nrc_A_mean"].to_numpy()

    sortie = pd.DataFrame({"id": df["id"],
                           "valence_chunks_weighted_mean": recaler(valence, "valence"),
                           "arousal_chunks_weighted_mean": recaler(arousal, "arousal")})
    sortie.to_csv(chemin_sortie, index=False)
    print(f"Écrit : {chemin_sortie} ({len(sortie)} lignes, {time.time() - debut:.1f} s)")
    print(sortie.drop(columns="id").agg(["mean", "std", "min", "max"]).round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=["entrainer", "predire"])
    p.add_argument("--train", default=None, help="par défaut : le x_train_final trouvé dans le Drive")
    p.add_argument("--entree", default=None, help="par défaut : le sample_x_test (sinon x_test_final) du Drive")
    p.add_argument("--sortie", default=None, help="par défaut : predictions.csv dans le dossier Drive")
    a = p.parse_args()

    monter_drive()
    if a.etape == "entrainer":
        chemin_train = a.train or trouver("*x_train_final*.csv")
        print("train :", chemin_train)
        entrainer(chemin_train)
    else:
        if a.entree:
            chemin_entree = a.entree
        else:
            try:
                chemin_entree = trouver("*sample_x_test*.csv")
            except FileNotFoundError:
                chemin_entree = trouver("*x_test_final*.csv")
        chemin_sortie = a.sortie or os.path.join(DOSSIER if os.path.isdir(DOSSIER) else ".", "predictions.csv")
        print("entrée :", chemin_entree)
        predire(chemin_entree, chemin_sortie)
