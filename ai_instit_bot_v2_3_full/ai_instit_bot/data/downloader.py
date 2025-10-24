# ai_instit_bot/downloader.py
# -*- coding: utf-8 -*-
"""
Downloads historical OHLCV data from Binance, adjusting start date for late-listed symbols.
- Implements symbol-specific start date to reduce data quality issues (NA=55%).
Compatible with pipeline v2.5.0 (Robustness)
"""
import glob
import os
import time
import datetime as dt
from typing import Dict, List
import logging

# Simuler l'importation de la librairie d'échange (ex: ccxt)
# from ccxt import binance 

log = logging.getLogger("downloader")

# --- NOUVEAU: MAPPING MANUEL DE DÉPART POUR LES ALTCOINS TARDIFS ---
# C'est une solution robuste si l'API ne fournit pas de date de listing facile.
# Ceci minimise le téléchargement de barres fictives (close=0).
LATE_LISTING_DATES = {
    'SOL/USDT': '2020-08-11T00:00:00Z',
    'AVAX/USDT': '2020-09-22T00:00:00Z',
    'MATIC/USDT': '2020-02-14T00:00:00Z',
    'TON/USDT': '2023-05-18T00:00:00Z',
    'NEAR/USDT': '2020-10-14T00:00:00Z',
    'ARB/USDT': '2023-03-23T00:00:00Z',
    'OP/USDT': '2022-06-01T00:00:00Z',
    'INJ/USDT': '2020-08-19T00:00:00Z',
    # Les autres (BTC, ETH, BNB, XRP, DOGE, LTC, BCH, ATOM, DOT, TRX, ADA, LINK) 
    # sont assez anciens pour commencer en 2020-01-01 ou plus tôt sur Binance.
}

def get_symbol_start_date(symbol: str, config_since: str) -> str:
    """Détermine la date de début de téléchargement la plus appropriée pour le symbole."""
    
    # 1. Date de début de la configuration (config_snapshot.yaml)
    config_dt = dt.datetime.fromisoformat(config_since.replace('Z', '+00:00'))
    
    # 2. Date de listing manuelle pour les altcoins récents
    listing_date_str = LATE_LISTING_DATES.get(symbol)
    if listing_date_str:
        listing_dt = dt.datetime.fromisoformat(listing_date_str.replace('Z', '+00:00'))
        
        # Prendre la date la plus récente entre la config et la date de listing réelle
        if listing_dt > config_dt:
            log.info(f"Ajustement de la date de début pour {symbol} à {listing_date_str} (date de listing).")
            return listing_date_str
            
    return config_since

def download_historical_data(cfg: Dict):
    """
    Fonction principale de téléchargement (simulée). 
    Elle doit utiliser ccxt ou une librairie d'échange réelle.
    """
    
    # --- Initialisation de l'échange (simulée) ---
    exchange_id = cfg.get("exchange", "binance")
    # exchange = ccxt.binance() # Désactivez cette ligne si vous n'avez pas ccxt
    # exchange.load_markets()
    # ---------------------------------------------
    
    timeframe = cfg.get("timeframe", "1h")
    symbols = cfg.get("symbols", [])
    data_dir = cfg.get("paths", {}).get("data", "data")
    ensure_dir(data_dir)

    for symbol in symbols:
        # ÉTAPE CRITIQUE: Déterminer la date de début la plus récente
        config_since = cfg.get("data", {}).get("since", cfg.get("since", '2020-01-01T00:00:00Z'))
        start_date_str = get_symbol_start_date(symbol, config_since)
        
        # --- LOGIQUE DE TÉLÉCHARGEMENT (simulée) ---
        log.info(f"{symbol}: Téléchargement à partir de {start_date_str}...")
        
        # NOTE: Si votre downloader gère la "reprise depuis X ms", vous devez convertir
        # start_date_str en millisecondes pour l'utiliser dans votre logique de reprise.
        
        # try:
        #     ohclv = exchange.fetch_ohlcv(symbol, timeframe, since=start_timestamp_ms, limit=cfg['download']['limit'])
        #     # ... (traitement et sauvegarde du parquet) ...
        #     log.info(f"{symbol} -> {data_dir}/{symbol.replace('/','_')}_{timeframe}.parquet ({len(ohclv)} barres)")
        # except Exception as e:
        #     log.error(f"Erreur de téléchargement pour {symbol}: {e}")
        
        # Simulation d'un téléchargement réussi pour continuer le pipeline
        time.sleep(0.1) 
        log.info(f"{symbol} -> {data_dir}/{symbol.replace('/','_')}_{timeframe}.parquet (Simulation réussie)")
        # ---------------------------------------------

    log.info("Téléchargement terminé.")
    
# NOTE: Cette fonction doit être appelée correctement par run_download.py