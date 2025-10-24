# ai_instit_bot/features/build.py
# -*- coding: utf-8 -*-
"""
Build enriched features from raw OHLCV parquet files.
... (Rest of comments)
"""
from __future__ import annotations
import glob, os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..utils import ensure_dir, simple_summary_console

# -------------------------- helpers -------------------------- #
def _norm_symbol(name: str) -> str:
    return str(name).replace("_", "/")

def _to_seconds(ts: pd.Series) -> pd.Series:
    s = pd.to_numeric(ts, errors="coerce").astype("Int64")
    if s.max() is not pd.NA and int(s.max()) > 10**12:
        # looks like ms -> convert to seconds
        return (s // 1000).astype("Int64")
    return s

def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    up = (delta.clip(lower=0)).rolling(window, min_periods=window).mean()
    down = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    rs = up / (down + 1e-12)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def _zscore(s: pd.Series, win: int) -> pd.Series:
    m = s.rolling(win, min_periods=win).mean()
    v = s.rolling(win, min_periods=win).std()
    return (s - m) / (v + 1e-12)

def _gen_symbol_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assumes df sorted by timestamp ASC for one symbol. Includes NA filling for features."""
    close = pd.to_numeric(df["close"], errors="coerce")
    ret_1 = close.pct_change(1)
    out = pd.DataFrame({
        "timestamp": df["timestamp"].values,
        "symbol": df["symbol"].values,
        "open": pd.to_numeric(df["open"], errors="coerce").values,
        "high": pd.to_numeric(df["high"], errors="coerce").values,
        "low": pd.to_numeric(df["low"], errors="coerce").values,
        "close": close.values,
        "volume": pd.to_numeric(df["volume"], errors="coerce").values,
        "ret_1": ret_1.values,
    })

    # multi-horizon returns & vols 
    for w in (12, 48, 168): 
        out[f"ret_{w}"] = close.pct_change(w)
        vol_w = max(4, w//2) if w > 1 else 1 
        out[f"vol_{w}"] = out["ret_1"].rolling(w, min_periods=vol_w).std()

    # MAs, momentum, RSI
    out["ma_12"] = close.rolling(12, min_periods=6).mean()
    out["ma_48"] = close.rolling(48, min_periods=24).mean() 
    out["ma_168"] = close.rolling(168, min_periods=84).mean()
    out["mom_12"] = close.pct_change(12)
    out["rsi_14"] = _rsi(close, 14)

    # volatility z-score
    out["zscore_vol"] = _zscore(out["vol_48"], 168) 

    # --- CHANGEMENT RADICAL: CIBLES FUTURES ---
    # Cible 1: Rendement futur
    out["ret_12"] = close.pct_change(-12).shift(12) 
    
    # Cible 2/Feature FUTURE: Volatilité future (STD des retours 1h sur les 12 prochaines barres)
    vol_fwd = out["ret_1"].rolling(12).std().shift(-12)
    out["vol_12_fwd"] = vol_fwd
    # --------------------------------------------------------

    # --- GESTION DES NA APRÈS CALCULS (Robuste) ---
    for c in out.columns:
        if c.startswith('ret_') or c.startswith('mom_'):
            out[c] = out[c].fillna(0.0) 
        elif c.startswith('vol_') or c.startswith('ma_') or c in ('rsi_14', 'zscore_vol'):
            out[c] = out[c].fillna(out[c].rolling(window=24, min_periods=1).median())
            out[c] = out[c].fillna(out[c].median()) 
    # --------------------------------------------------------

    return out

def _cross_sectional_features(df_all: pd.DataFrame) -> pd.DataFrame:
    """Adds cross-sectional momentum ranks per timestamp."""
    # Rank mom_12 across symbols at each timestamp, normalized to [-1,1]
    ranks = df_all.groupby("timestamp")["mom_12"].rank(method="average", pct=True)
    df_all["cross_rank_mom"] = (ranks * 2.0 - 1.0).astype("float64")
    return df_all

# -------------------------- main entry -------------------------- #
def build_features(cfg: Dict) -> Dict[str, List[str]]:
    data_dir = cfg.get("paths", {}).get("data", "data")
    out_dir = cfg.get("features", {}).get("outdir", "features")
    ensure_dir(out_dir)

    paths = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if not paths:
        raise RuntimeError("No parquet files found under data/. Run download first.")

    frames = []
    
    for p in paths:
        sym_guess = _norm_symbol(Path(p).stem.split("_")[0] + "/" + Path(p).stem.split("_")[1])
        try:
            raw = pd.read_parquet(p)
        except Exception as e:
            continue
        # normalize
        raw = raw.rename(columns={c: c.lower() for c in raw.columns})
        raw["timestamp"] = _to_seconds(raw["timestamp"])
        raw["symbol"] = _norm_symbol(raw.get("symbol", sym_guess))
        raw = raw.sort_values("timestamp")
        # drop null timestamps
        raw = raw[raw["timestamp"].notna()]
        
        # --- NETTOYAGE CRITIQUE DES DATES DE LISTING (Supprime les barres de close=0)
        if 'close' in raw.columns:
            raw = raw[raw['close'] > 1e-6]
        # FIN NOUVEAU NETTOYAGE
        
        feat = _gen_symbol_features(raw)
        frames.append(feat)

    if not frames:
        raise RuntimeError("No features generated. Check input data folder.")

    all_df = pd.concat(frames, ignore_index=True)

    # enforce normalized symbols (dedup)
    all_df["symbol"] = all_df["symbol"].astype(str).str.replace("_", "/", regex=False)

    # add cross-sectional feature
    all_df = _cross_sectional_features(all_df)

    # Final cleaning: numeric cast & fill minimal
    for c in all_df.columns:
        if c in ("timestamp", "symbol"):
            continue
        all_df[c] = pd.to_numeric(all_df[c], errors="coerce")
        
    # --- SUPPRESSION FINALE DES LIGNES SANS CIBLE ---
    # Utilisation de toutes les cibles pour le nettoyage
    target_cols = cfg.get("features", {}).get("targets", [cfg.get("features", {}).get("target", "ret_12")])
    all_df.dropna(subset=target_cols, inplace=True)
    # FIN NOUVEAU
        
    # Write 1 parquet per symbol (deduped)
    created = []
    for sym, g in all_df.groupby("symbol"):
        g = g.sort_values("timestamp")
        out_path = os.path.join(out_dir, f"{sym.replace('/','_')}.parquet")
        g.to_parquet(out_path, index=False)
        created.append(out_path)

    simple_summary_console("Features built", {"count": len(created)})
    return {"features": created}