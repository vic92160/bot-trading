# ai_instit_bot/validation/walkforward.py (v2.5.0 - CORRECTION IMPORT #3)
# ... (imports précédents)
import json, logging, math, os
from typing import List, Dict, Any
import numpy as np, pandas as pd
from ..utils import ensure_dir, simple_summary_console, _bars_per_year_from_timeframe, _load_features_dir 

log = logging.getLogger("validation.walkforward")

# --- NOUVELLE FONCTION AJOUTÉE POUR CORRIGER LE NAMERROR ---
def _load_feature_list(model_name: str = "ensemble_v2") -> List[str]:
    """
    Charge la liste des features du fichier JSON généré après l'entraînement.
    Ceci est essentiel pour aligner les données d'entrée X.
    """
    features_path = os.path.join("models", f"{model_name}.features.json")
    if not os.path.exists(features_path):
        # Fallback robuste : si le fichier n'existe pas, on utilise les colonnes par défaut.
        log.warning(f"Feature list not found at {features_path}. Using minimal features.")
        return ['open', 'high', 'low', 'close', 'volume', 'ret_1', 'mom_12', 'rsi_14']
    
    try:
        with open(features_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("features", [])
    except Exception as e:
        log.error(f"Error loading feature list from JSON: {e}")
        return []

# --- Fonction d'aide pour charger l'ensemble de modèles ---
# Note: La fonction _predict_from_ensemble n'est pas définie ici, mais elle est supposée charger 
# les modèles 'ensemble_ret_12_v1.json' et 'ensemble_vol_12_fwd_v1.json' si le multi-cible est activé.
# En attendant, nous continuons avec les fonctions existantes.

# ... (fonctions _hysteresis_positions_for_symbol et _filter_signal_by_cost inchangées) ...

def run_walkforward_with_stress(cfg: Dict[str, Any], *args, **kwargs) -> Dict[str, Any]:
    features_dir = cfg.get("features",{}).get("outdir","features")
    outdir = "backtests"; ensure_dir(outdir)

    tr = cfg.get("trading",{}) or {}
    fee_bps = float(tr.get("fee_bps",3.0))
    min_signal=float(tr.get("min_signal",0.06))
    # ... (le reste de l'extraction des paramètres est inchangé) ...
    slippage_vol_clip = float(slip.get("vol_clip", 0.05))

    timeframe=cfg.get("timeframe","1h"); bpy=int(tr.get("bars_per_year", _bars_per_year_from_timeframe(timeframe)))
    windows=int(cfg.get("validation",{}).get("windows",64))

    df = _load_features_dir(features_dir)

    target_col=None
    for c in df.columns:
        if c.lower() in ("ret_1","return_1","label_fwd1","ret_12"):
            target_col=c; break
    if target_col is None: target_col="ret_1"

    # L'erreur se produit ici.
    feature_list = _load_feature_list() 
    X, _ = _make_X(df, target_col, feature_list)
    raw_pred = _predict_from_ensemble(X)

    # ... (le reste de la fonction run_walkforward_with_stress est inchangé) ...