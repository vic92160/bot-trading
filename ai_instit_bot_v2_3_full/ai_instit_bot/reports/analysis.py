
# ai_instit_bot/reports/analysis.py  (v2.4.6)
# - Robust timestamp normalization + CLAMP to plausible bounds to avoid OOB
# - Normalize symbols before grouping (kill *_USDT duplicates)
from __future__ import annotations
import json, os, glob, time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except Exception:
    lgb = None

from ..utils import ensure_dir

MAX_FILES_DEFAULT = 10

# Plausible epoch bounds: 2013-01-01 .. now + 7d
_EPOCH_MIN = int(pd.Timestamp("2013-01-01", tz="UTC").timestamp())
_EPOCH_MAX = int(pd.Timestamp.utcnow().timestamp()) + 7*24*3600

def _normalize_symbols(df: pd.DataFrame) -> pd.DataFrame:
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str).str.replace("_","/", regex=False)
    return df

def _to_seconds(arr: pd.Series) -> pd.Series:
    s = pd.to_numeric(arr, errors="coerce")
    if s.dropna().empty:
        return s.astype("Int64")
    m = float(s.dropna().max())
    # Detect unit
    if m > 1e16:      # nanoseconds
        s = s / 1_000_000_000.0
    elif m > 1e12:    # milliseconds
        s = s / 1_000.0
    # Clamp to plausible bounds
    s = s.clip(lower=_EPOCH_MIN, upper=_EPOCH_MAX)
    return s.round().astype("Int64")

def _safe_write_json(path: Path, payload: Dict) -> bool:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return True
    except Exception:
        return False

def _symbol_stats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("symbol", dropna=True)
    out = pd.DataFrame({
        "bars": g.size(),
        "start_ts": g["timestamp"].min(),
        "end_ts": g["timestamp"].max(),
    }).reset_index()

    start_s = _to_seconds(out["start_ts"])
    end_s   = _to_seconds(out["end_ts"])
    start_dt = pd.to_datetime(start_s, unit="s", utc=True, errors="coerce")
    end_dt   = pd.to_datetime(end_s,   unit="s", utc=True, errors="coerce")

    out["start_dt_utc"] = start_dt.dt.tz_convert("UTC").dt.tz_localize(None)
    out["end_dt_utc"]   = end_dt.dt.tz_convert("UTC").dt.tz_localize(None)
    return out

def _corr_by_symbol(df: pd.DataFrame) -> pd.DataFrame:
    piv = df.pivot_table(index="timestamp", columns="symbol", values="ret_1", aggfunc="mean")
    return piv.corr(min_periods=200)

def generate_internal_analysis(cfg: Dict, max_files: int = MAX_FILES_DEFAULT) -> List[str]:
    created: List[str] = []
    outdir = Path("backtests") / "analysis"
    ensure_dir(outdir)

    feats_dir = cfg.get("features", {}).get("outdir", "features")
    feat_files = glob.glob(os.path.join(feats_dir, "*.parquet"))
    if not feat_files:
        return created

    df = pd.concat([pd.read_parquet(f) for f in feat_files], ignore_index=True)
    df = _normalize_symbols(df).sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = _to_seconds(df["timestamp"])

    # Dataset summary with robust ts
    if len(created) < max_files:
        ts = df["timestamp"].dropna()
        summary = {
            "rows": int(len(df)),
            "features": int(len([c for c in df.columns if c not in ("timestamp","symbol")])), 
            "symbols": sorted(list(map(str, df["symbol"].dropna().unique()))),
            "timeframe": cfg.get("timeframe", "1h"),
            "timestamp_start": int(ts.min()) if len(ts) else None,
            "timestamp_end": int(ts.max()) if len(ts) else None,
        }
        if summary["timestamp_start"] is not None:
            summary["date_start_utc"] = pd.to_datetime(summary["timestamp_start"], unit="s", utc=True).isoformat()
        if summary["timestamp_end"] is not None:
            summary["date_end_utc"]   = pd.to_datetime(summary["timestamp_end"],   unit="s", utc=True).isoformat()
        p = outdir / "dataset_summary.json"
        if _safe_write_json(p, summary): created.append(str(p))

    # Coverage
    if len(created) < max_files:
        cov = _symbol_stats(df)
        p = outdir / "symbol_coverage.csv"
        cov.to_csv(p, index=False); created.append(str(p))

    # Data quality
    if len(created) < max_files:
        dq = {}
        sel = df.select_dtypes(include=["float64","float32","int64","Int64","int32","float"])
        for c in sel.columns:
            na = int(sel[c].isna().sum())
            dq[c] = {"na": na, "na_rate": float(na) / max(1, len(sel))}
        p = outdir / "data_quality.json"
        if _safe_write_json(p, dq): created.append(str(p))

    # Feature importance
    feature_cols = [c for c in df.columns if c not in ("ret_1","timestamp","symbol")]
    booster = None
    if lgb is not None:
        try:
            booster = lgb.Booster(model_file="models/ensemble_v2.json")
        except Exception:
            booster = None
    if booster is not None and feature_cols and len(created) < max_files:
        try:
            fi = booster.feature_importance(importance_type="gain")
            names = booster.feature_name() or feature_cols[:len(fi)]
            imp = pd.DataFrame({"feature": names, "gain": fi}).sort_values("gain", ascending=False)
            p_csv = outdir / "feature_importance.csv"
            imp.to_csv(p_csv, index=False); created.append(str(p_csv))
            if len(created) < max_files:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                top = imp.head(25)
                plt.figure(figsize=(8, 6))
                plt.barh(top["feature"][::-1], top["gain"][::-1])
                plt.xlabel("Gain (importance)")
                plt.tight_layout()
                p_png = outdir / "feature_importance.png"
                plt.savefig(p_png, dpi=120); plt.close()
                created.append(str(p_png))
        except Exception:
            pass

    # Correlation matrix
    if len(created) < max_files:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            corr = _corr_by_symbol(df)
            plt.figure(figsize=(7, 6))
            plt.imshow(corr.values, aspect="auto", interpolation="nearest")
            plt.colorbar(label="corr(ret_1)")
            plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
            plt.yticks(range(len(corr.index)), corr.index, fontsize=8)
            plt.title("Correlation matrix (ret_1 by symbol)")
            plt.tight_layout()
            p = outdir / "corr_matrix.png"
            plt.savefig(p, dpi=120); plt.close()
            created.append(str(p))
        except Exception:
            pass

    # Rolling vol BTC
    if len(created) < max_files:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            sym = "BTC/USDT" if "BTC/USDT" in df["symbol"].unique() else df["symbol"].iloc[0]
            sub = df[df["symbol"] == sym].copy()
            sub["ret_1"] = pd.to_numeric(sub["ret_1"], errors="coerce").fillna(0.0)
            sub["roll_vol"] = sub["ret_1"].rolling(24*30, min_periods=24*7).std()
            plt.figure(figsize=(8,3))
            plt.plot(sub["roll_vol"].values)
            plt.title(f"Rolling volatility - {sym}")
            plt.tight_layout()
            p = outdir / f"rolling_volatility_{sym.replace('/','_')}.png"
            plt.savefig(p, dpi=120); plt.close()
            created.append(str(p))
        except Exception:
            pass

    # Snapshot config
    if len(created) < max_files:
        try:
            import yaml
            p = outdir / "config_snapshot.yaml"
            with open(p, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
            created.append(str(p))
        except Exception:
            pass

    # Metrics copy
    if len(created) < max_files:
        p_metrics = Path("backtests") / "walkforward_v2.json"
        if p_metrics.exists():
            try:
                payload = json.loads(p_metrics.read_text(encoding="utf-8"))
                p_out = outdir / "metrics_summary.json"
                with open(p_out, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                created.append(str(p_out))
            except Exception:
                pass

    # Sample
    if len(created) < max_files:
        try:
            sample = df.head(200)
            p = outdir / "sample_rows.parquet"
            sample.to_parquet(p, index=False)
            created.append(str(p))
        except Exception:
            pass

    return created
