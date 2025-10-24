import logging, os, csv
from typing import List, Dict, Any
log = logging.getLogger("regimes.detect")

def compute_regime_labels(features_dir: str, n_clusters: int = 3) -> Dict[str, int]:
    """
    Essaie k-means sur vol_20 et |z_close|; fallback heuristique sur quantiles.
    Renvoie un mapping fichier->regime_id par défaut; ici, on crée un seul cluster global (V2 simple).
    """
    # V2 minimal : on renvoie un régime "normal" (1) pour tous (agrégation cross-assets)
    # Les versions suivantes pourront affiner par série et par fenêtre d'entraînement.
    return {"global_regime": 1}
