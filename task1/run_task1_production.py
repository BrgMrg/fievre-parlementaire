# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3

import os
import numpy as np
import pandas as pd
from scipy.special import ndtri

# Constantes figées et calibrées pour la Tâche 1 (Arousal)
MU_AROUSAL = 0.520
SD_AROUSAL = 0.075

# Vecteurs et paramètres optimaux de la combinaison linéaire
COLONNES_BRUTES = [
    "nrc_A_mean", 
    "nrc_V_mean_abs_neutral", 
    "exclamation_density", 
    "interruption_cue_present", 
    "ctx_high_arousal_fraction", 
    "log_n_words"
]

# Poids optimisés trouvés par projection orthogonale w = C^-1 @ rho
POIDS_OPTIMAUX = np.array([
    0.3995,  # nrc_A_mean
    0.0521,  # nrc_V_mean_abs_neutral
    -0.0811, # exclamation_density
    0.0825,  # interruption_cue_present
    0.2014,  # ctx_high_arousal_fraction
    -0.1983  # log_n_words (le signe négatif applique naturellement l'effet inverse '~')
])

def predict_arousal(input_path: str, output_path: str) -> None:
    """
    Fonction d'inférence ultra-rapide, autonome et robuste pour prédire l'arousal.
    """
    # Chargement par morceaux
    chunks = pd.read_csv(input_path, usecols=["id", "source"] + COLONNES_BRUTES, chunksize=150_000)
    df = pd.concat(chunks, ignore_index=True)
    
    # Tri par id pour assurer l'alignement de la soumission
    df = df.sort_values("id").reset_index(drop=True)
    
    # Transformation & Normalisation en Rangs Gaussiens
    M = np.zeros((len(df), len(COLONNES_BRUTES)), dtype=np.float64)
    
    for idx, col in enumerate(COLONNES_BRUTES):
        x = df[col].astype("float64")
        # Imputation par groupe (source) et repli par médiane générale
        x = x.fillna(x.groupby(df["source"].astype(str)).transform("median")).fillna(x.median())
        
        # Rangs Gaussiens
        rangs = x.rank(method="average")
        u = (rangs - 0.5) / len(x)
        M[:, idx] = ndtri(u.to_numpy())
        
    # Combinaison linéaire des signaux gaussiens
    z_comb = M @ POIDS_OPTIMAUX
    
    # Standardisation finale
    z_comb_std = (z_comb - z_comb.mean()) / (z_comb.std() + 1e-12)
    
    # Projection sur l'échelle cible de l'arousal
    predictions = np.clip(MU_AROUSAL + SD_AROUSAL * z_comb_std, 0, 1).astype("float32")
    
    # Sauvegarde des résultats au format requis
    pd.DataFrame({
        "id": df["id"],
        "arousal_chunks_weighted_mean": predictions
    }).to_csv(output_path, index=False)
    
    print(f"Inférence terminée. Fichier écrit dans : {output_path}")

if __name__ == "__main__":
    # Simulation d'un appel autonome
    entree = "data/x_test_final.csv"
    sortie = "outputs/predictions_arousal.csv"
    if os.path.exists(entree):
        predict_arousal(entree, sortie)
    else:
        print("Données d'entrée non disponibles pour la simulation d'inférence.")
