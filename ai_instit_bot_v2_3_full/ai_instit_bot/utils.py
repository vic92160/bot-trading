# --- CONTENU COMPLET DU FICHIER utils.py (avec toutes les corrections) ---
import logging
import os
import yaml # Ajouté pour load_yaml
import pandas as pd # Ajouté pour _load_features_dir
import glob # Ajouté pour _load_features_dir

log = logging.getLogger("utils")

# Fonction utilitaire pour s'assurer qu'un répertoire existe
def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

# Fonction utilitaire pour un affichage console rapide
def simple_summary_console(title, data):
    log.info("-" * 40)
    log.info(f"{title}:")
    for key, value in data.items():
        log.info(f"  {key}: {value}")
    log.info("-" * 40)

# 1. FONCTION AJOUTÉE: Chargement YAML
def load_yaml(filepath: str) -> dict:
    """Charge un fichier YAML en tant que dictionnaire."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# 2. FONCTION AJOUTÉE: Calcul des barres par an
def _bars_per_year_from_timeframe(timeframe: str) -> int:
    """Calcule le nombre de barres par an pour un timeframe donné."""
    if timeframe == '1m':
        return 60 * 24 * 365
    elif timeframe == '5m':
        return 60 * 24 * 365 // 5
    elif timeframe == '1h':
        return 24 * 365 
    elif timeframe == '1d':
        return 365
    else:
        return 8760 

# 3. FONCTION AJOUTÉE: Chargement des features (implémentation standard)
def _load_features_dir(features_dir: str) -> pd.DataFrame:
    """Charge tous les fichiers parquet d'un répertoire de features dans un seul DataFrame."""
    paths = glob.glob(os.path.join(features_dir, "*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet feature files found in {features_dir}")
        
    frames = []
    for p in paths:
        try:
            frames.append(pd.read_parquet(p))
        except Exception as e:
            log.warning(f"Skipping feature file {p} due to error: {e}")
            
    if not frames:
        raise RuntimeError("Could not load any features.")
        
    df = pd.concat(frames, ignore_index=True)
    return df