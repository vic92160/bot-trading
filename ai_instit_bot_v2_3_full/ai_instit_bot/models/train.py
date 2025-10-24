# ai_instit_bot/training/train.py
# -*- coding: utf-8 -*-
"""
Trains the LightGBM ensemble model(s) on features.
- Implements time decay sample weighting.
- Handles multi-target training (ret_12 and vol_12_fwd).
- Saves model and feature list.
Compatible with pipeline v2.5.0 (Robustness)
"""
from __future__ import annotations
import json, logging, os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb

from ..utils import ensure_dir, simple_summary_console

log = logging.getLogger("training.train")

# -------------------------- helpers -------------------------- #

def _load_features_for_training(cfg: Dict, target_col: str) -> Tuple[pd.DataFrame, List[str]]:
    """Loads feature data and prepares X, y, and feature list."""
    features_dir = cfg.get("features", {}).get("outdir", "features")
    # Tente de charger un fichier unique 'all_features.parquet' si le pipeline le crée
    all_path = os.path.join(features_dir, "all_features.parquet")
    if os.path.exists(all_path):
        df = pd.read_parquet(all_path)
    else:
        # Fallback pour charger individuellement (moins performant)
        paths = [os.path.join(features_dir, fn) for fn in os.listdir(features_dir) if fn.endswith(".parquet")]
        if not paths:
            raise ValueError(f"No features found in {features_dir}")
        frames = [pd.read_parquet(p) for p in paths]
        df = pd.concat(frames, ignore_index=True)

    # Nettoyage final: assure que les colonnes nécessaires existent
    all_features = cfg.get("features", {}).get("include", [])
    
    # Sécurité: supprime les lignes où la cible est NA (même après build.py)
    df.dropna(subset=[target_col], inplace=True) 

    feature_list = [f for f in all_features if f not in ("timestamp", "symbol", target_col)]
    X = df[feature_list].astype("float32").values
    y = df[target_col].astype("float32").values
    
    return df, X, y, feature_list

def _get_sample_weights(df: pd.DataFrame, halflife_days: float) -> np.ndarray:
    """
    CALCUL RADICAL: Crée des poids d'échantillon basés sur la décadence temporelle (halflife).
    Les données plus récentes ont un poids plus élevé.
    """
    if 'timestamp' not in df.columns or halflife_days <= 0:
        log.info("No time decay applied.")
        return np.ones(len(df), dtype=np.float32)

    # Convertir halflife en secondes
    halflife_seconds = halflife_days * 24 * 3600
    
    # Trouver le timestamp maximum
    max_ts = df['timestamp'].max()
    
    # Calculer le temps écoulé (en secondes)
    delta_t = max_ts - df['timestamp'].values.astype(float)
    
    # Poids exponentiel: weight = 0.5 ^ (delta_t / halflife_seconds)
    weights = np.power(0.5, delta_t / halflife_seconds).astype(np.float32)
    
    # Normalisation pour que les poids somment à la taille du dataset (non strictement nécessaire mais aide à l'échelle)
    weights = weights / weights.mean() 
    
    log.info("Applied time decay weights (Halflife: %.1f days). Min weight: %.4f", 
             halflife_days, weights.min())
    return weights

def _get_lgbm_params(cfg: Dict) -> Dict:
    """Extracts LightGBM params from config, prioritizing robustness."""
    train_cfg = cfg.get("training", {})
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'device': train_cfg.get("device", "cpu"),
        'learning_rate': train_cfg.get("learning_rate", 0.01), # Utiliser le LR robuste
        'num_leaves': train_cfg.get("num_leaves", 63),       # Réduction des feuilles
        'max_depth': train_cfg.get("max_depth", 8),           # Limitation de la profondeur
        'feature_fraction': train_cfg.get("feature_fraction", 0.9),
        'bagging_fraction': train_cfg.get("bagging_fraction", 0.8),
        'bagging_freq': train_cfg.get("bagging_freq", 5),
        'lambda_l1': train_cfg.get("lambda_l1", 0.1),         # Régularisation L1 (Robuste)
        'lambda_l2': train_cfg.get("lambda_l2", 0.1),         # Régularisation L2 (Robuste)
        'verbose': train_cfg.get("verbose", -1),
        'n_jobs': -1,
        'seed': cfg.get("robustness", {}).get("seed", 42),
    }
    return params

def _save_model_and_features(model: lgb.Booster, feature_list: List[str], target_col: str, model_name: str, outdir: str):
    """Saves the LightGBM model and its feature list."""
    ensure_dir(outdir)
    
    # 1. Sauvegarde du modèle
    model_path = os.path.join(outdir, f"{model_name}.json")
    model.save_model(model_path)
    
    # 2. Sauvegarde de la liste des features
    features_path = os.path.join(outdir, f"{model_name}.features.json")
    payload = {
        "features": feature_list,
        "target": target_col,
        "model_type": "lgbm_time_decay"
    }
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    
    log.info("Model %s saved to %s", model_name, model_path)
    simple_summary_console(f"Model Trained ({target_col})", {"path": model_path})


# -------------------------- main entry -------------------------- #

def train_model_ensemble(cfg: Dict) -> Dict[str, List[str]]:
    """
    Trains multiple LightGBM models for the ensemble based on targets defined in config.
    """
    outdir = cfg.get("paths", {}).get("models", "models")
    targets = cfg.get("features", {}).get("targets", ["ret_12"]) # Multi-cible
    
    # Paramètres d'entraînement partagés
    train_cfg = cfg.get("training", {})
    num_boost_round = train_cfg.get("num_boost_round", 1500)
    halflife = train_cfg.get("time_decay_halflife_days", 120)
    
    trained_models = {}

    # Boucle sur les cibles (ret_12, vol_12_fwd, etc.)
    for target_col in targets:
        log.info("Starting training for target: %s", target_col)
        
        try:
            df, X, y, feature_list = _load_features_for_training(cfg, target_col)
        except Exception as e:
            log.error("Failed to load or prepare data for %s: %s", target_col, e)
            continue
            
        # 1. Calcul des poids d'échantillon (Sample Weights)
        sample_weights = _get_sample_weights(df, halflife)
        
        # 2. Préparation du jeu de données LightGBM
        lgb_train = lgb.Dataset(
            X, 
            y, 
            feature_name=feature_list,
            weight=sample_weights # Utilisation des poids temporels
        )

        # 3. Définition des paramètres
        params = _get_lgbm_params(cfg)
        
        # Le modèle de volatilité nécessite parfois un objectif différent (ex: MAE, Huber)
        # Mais pour la simplicité et la robustesse de l'ensemble, nous gardons la régression par défaut (RMSE).
        
        # 4. Entraînement
        model = lgb.train(
            params,
            lgb_train,
            num_boost_round=num_boost_round,
        )
        
        # 5. Sauvegarde
        model_name = f"ensemble_{target_col}_v1" # Nommage explicite
        _save_model_and_features(model, feature_list, target_col, model_name, outdir)
        trained_models[target_col] = model_name
        
    
    if not trained_models:
        raise RuntimeError("No models were successfully trained.")
        
    return {"models": list(trained_models.values())}