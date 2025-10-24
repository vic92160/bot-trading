# scripts/run_download.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, logging, os, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import ccxt
import pandas as pd

try:
    from ai_instit_bot.utils import load_yaml, ensure_dir
except Exception:
    import yaml
    def load_yaml(p: str) -> Dict:
        with open(p, "r", encoding="utf-8") as f: return yaml.safe_load(f)
    def ensure_dir(p: str) -> None:
        Path(p).mkdir(parents=True, exist_ok=True)

LOG = logging.getLogger("scripts.run_download")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

def _ms_per_bar(tf: str) -> int:
    tf = tf.lower()
    if tf.endswith("ms"): return int(tf[:-2])
    if tf.endswith("m"):  return int(tf[:-1]) * 60_000
    if tf.endswith("h"):  return int(tf[:-1]) * 3_600_000
    if tf.endswith("d"):  return int(tf[:-1]) * 86_400_000
    return 3_600_000

def _parquet_name(symbol: str, timeframe: str) -> str:
    return f"{symbol.replace('/', '_')}_{timeframe}.parquet"

def _read_parquet(path: Path) -> Optional[pd.DataFrame]:
    if path.exists() and path.stat().st_size > 0:
        try:
            return pd.read_parquet(path)
        except Exception as e:
            LOG.warning("Parquet unreadable (%s): %s", path, e)
    return None

def _write_parquet_sorted(df: pd.DataFrame, path: Path) -> None:
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    df.to_parquet(path, index=False)

def _last_ts_ms(df: pd.DataFrame) -> Optional[int]:
    if df is None or df.empty: return None
    ts = pd.to_numeric(df["timestamp"], errors="coerce").dropna()
    return int(ts.iloc[-1]) if not ts.empty else None

def _safe_sleep(ex):
    time.sleep(max(0.001, (ex.rateLimit or 500) / 1000.0))

def _calc_optimal_since(cfg: Dict, timeframe: str) -> int:
    data_cfg = (cfg or {}).get("data", {}) or {}
    since_txt = data_cfg.get("since")
    if since_txt:
        try:
            dt = datetime.fromisoformat(since_txt.replace("Z", "+00:00"))
        except Exception:
            dt = datetime.strptime(since_txt, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    lookback_map = data_cfg.get("lookback_years_by_tf", {}) or {}
    yrs = float(lookback_map.get(timeframe, 3.8))
    val_years = float(data_cfg.get("val_years", 0.5))
    buffer_days = int(data_cfg.get("buffer_days", 7))
    total_years = max(0.5, yrs + val_years)
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=int(total_years * 365 + buffer_days))
    return int(start.timestamp() * 1000)

def _fetch_loop(ex, symbol: str, timeframe: str, since_ms: int, limit: int = 1000) -> pd.DataFrame:
    ms_per = _ms_per_bar(timeframe)
    all_rows: List[List[float]] = []
    cursor = since_ms
    end_ms = int(time.time() * 1000)
    while cursor < end_ms - ms_per:
        retries = 0
        while True:
            try:
                rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=limit)
                break
            except Exception as e:
                retries += 1
                if retries > 5: raise
                LOG.warning("retry %s %s %s since=%s: %s", retries, ex.id, symbol, cursor, e)
                time.sleep(1 + 0.5 * retries)
        _safe_sleep(ex)
        if not rows:
            cursor += limit * ms_per
            continue
        all_rows.extend(rows)
        last_ts = rows[-1][0]
        cursor = max(cursor + ms_per, last_ts + ms_per)
    if not all_rows:
        return pd.DataFrame(columns=["timestamp","open","high","low","close","volume"])
    df = pd.DataFrame(all_rows, columns=["timestamp","open","high","low","close","volume"])
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").astype("int64")
    return df

def download(cfg: Dict, force: bool = False, limit: Optional[int] = None) -> None:
    syms = cfg.get("symbols", ["BTC/USDT"])
    tf = cfg.get("timeframe", "1h")
    ensure_dir("data")
    ex = ccxt.binance({"enableRateLimit": True})
    batch = limit or 1000
    LOG.info("Exchange=%s timeframe=%s symbols=%s", ex.id, tf, ", ".join(syms))
    for sym in syms:
        path = Path("data") / _parquet_name(sym, tf)
        existing = None if force else _read_parquet(path)
        if existing is not None and not existing.empty:
            start_ms = _last_ts_ms(existing)
            if start_ms is None:
                start_ms = _calc_optimal_since(cfg, tf)
            else:
                start_ms = start_ms + _ms_per_bar(tf)
            LOG.info("%s: reprise depuis %s (ms)", sym, start_ms)
        else:
            if path.exists() and force:
                try: path.unlink()
                except Exception: pass
            start_ms = _calc_optimal_since(cfg, tf)
            LOG.info("%s: telechargement complet depuis %s (ms)", sym, start_ms)
        df_new = _fetch_loop(ex, sym, tf, start_ms, limit=batch)
        if existing is None or existing.empty:
            df_all = df_new
        elif df_new is None or df_new.empty:
            df_all = existing
        else:
            df_all = pd.concat([existing, df_new], ignore_index=True)
        if df_all is None or df_all.empty:
            LOG.warning("%s: aucune donnee", sym); continue
        _write_parquet_sorted(df_all, path)
        LOG.info("%s -> %s (%d barres)", sym, path, len(df_all))

def parse_args(argv: List[str]):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)

def main(argv: List[str]):
    args = parse_args(argv)
    cfg = load_yaml(args.config)
    download(cfg, force=args.force, limit=args.limit)

if __name__ == "__main__":
    main(sys.argv[1:])
