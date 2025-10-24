# ai_instit_bot/analysis/report_generator.py
import os
import json
import math
import logging
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..utils import ensure_dir

log = logging.getLogger("analysis.report_generator")


def _bars_per_year_from_timeframe(tf: str) -> int:
    tf = (tf or "").lower()
    if tf.endswith("m"):
        try:
            m = int(tf[:-1])
            return int((60 // max(m, 1)) * 24 * 365)
        except Exception:
            return 35040  # fallback 15m
    if tf.endswith("h"):
        try:
            h = int(tf[:-1])
            return int((24 // max(h, 1)) * 365)
        except Exception:
            return 8760   # fallback 1h
    if tf.endswith("d"):
        return 365
    return 8760  # default 1h


def _compute_annualized(ret: np.ndarray, bars_per_year: int) -> Dict[str, float]:
    ret = np.array(ret, dtype=float)
    n = len(ret)
    if n == 0:
        return {"cagr": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_drawdown": 0.0, "calmar": 0.0}

    eq = np.cumprod(1.0 + ret)
    eq = np.where(np.isfinite(eq), eq, 1.0)

    years = max(n / max(bars_per_year, 1), 1e-9)
    cagr = float((eq[-1] ** (1.0 / years)) - 1.0)

    mu = np.mean(ret)
    sigma = np.std(ret, ddof=1)
    ann_vol = float(sigma * math.sqrt(bars_per_year))
    sharpe = float((mu / (sigma + 1e-12)) * math.sqrt(bars_per_year)) if sigma > 0 else 0.0
    downside = np.std(np.clip(ret, a_min=None, a_max=0.0))
    sortino = float((mu / (downside + 1e-12)) * math.sqrt(bars_per_year)) if downside > 0 else 0.0

    roll_max = np.maximum.accumulate(eq)
    dd = (eq / (roll_max + 1e-12)) - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    return {"cagr": cagr, "ann_vol": ann_vol, "sharpe": sharpe, "sortino": sortino, "max_drawdown": max_dd, "calmar": calmar}


def _read_all_feature_frames(features_dir: str, max_rows: int = 200_000) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    if not os.path.isdir(features_dir):
        return pd.DataFrame()

    for fn in sorted(os.listdir(features_dir)):
        if not fn.endswith(".csv"):
            continue
        p = os.path.join(features_dir, fn)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            continue
        try:
            df = pd.read_csv(p)
            keep = [c for c in df.columns if c in ("timestamp", "ret_1", "label_fwd12", "close", "open", "high", "low", "volume")]
            keep += [c for c in df.columns if c not in keep][:32]
            df = df[keep]
            frames.append(df)
        except Exception as e:
            log.warning("Skip features file %s: %s", fn, e)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if len(out) > max_rows:
        out = out.tail(max_rows).reset_index(drop=True)
    return out


def _write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _write_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _save_equity_and_hist(ret_series: np.ndarray, outdir: str) -> List[str]:
    created: List[str] = []
    if ret_series is None or len(ret_series) == 0:
        return created

    eq = np.cumprod(1.0 + ret_series)
    eq = np.where(np.isfinite(eq), eq, 1.0)

    # Equity curve
    plt.figure()
    plt.plot(eq)
    plt.title("Equity Curve")
    plt.xlabel("Bars")
    plt.ylabel("Equity (index)")
    eq_path = os.path.join(outdir, "equity_curve.png")
    plt.savefig(eq_path, bbox_inches="tight")
    plt.close()
    created.append(eq_path)

    # Histogram of returns
    plt.figure()
    plt.hist(ret_series, bins=50)
    plt.title("Returns Distribution")
    plt.xlabel("Return per bar")
    plt.ylabel("Frequency")
    hist_path = os.path.join(outdir, "returns_hist.png")
    plt.savefig(hist_path, bbox_inches="tight")
    plt.close()
    created.append(hist_path)

    return created


def generate_instit_reports(cfg: Dict[str, Any], results: Dict[str, Any], base_reports_dir: str = "reports") -> List[str]:
    """
    Produit des rapports complémentaires (total ≤ 10 avec les summary/key_metrics).
    Ajouts ici: metrics.json, risk.txt, attribution.txt, equity_curve.png, returns_hist.png, instit_report.md
    """
    ensure_dir(base_reports_dir)
    created: List[str] = []

    # 1) Charger walkforward_v2.json
    wf_path = os.path.join("backtests", "walkforward_v2.json")
    wf = {}
    try:
        with open(wf_path, "r", encoding="utf-8") as f:
            wf = json.load(f)
    except Exception:
        wf = dict(results or {})

    # 2) Charger features pour stats supplémentaires
    features_dir = cfg.get("features", {}).get("outdir", "features")
    df = _read_all_feature_frames(features_dir)
    bars_per_year = _bars_per_year_from_timeframe(cfg.get("timeframe", "1h"))

    # Proxy rendements pour analyse
    ret_series = None
    if not df.empty:
        if "label_fwd12" in df.columns:
            ret_series = pd.to_numeric(df["label_fwd12"], errors="coerce").dropna().values
        elif "ret_1" in df.columns:
            ret_series = pd.to_numeric(df["ret_1"], errors="coerce").dropna().values

    # 3) Calculs enrichis
    enriched_stats: Dict[str, Any] = {}
    if ret_series is not None and len(ret_series) > 5:
        enriched_stats = _compute_annualized(ret_series, bars_per_year)
        # moments + VaR
        try:
            from scipy.stats import skew, kurtosis
            enriched_stats["skewness"] = float(skew(ret_series, bias=False))
            enriched_stats["kurtosis"] = float(kurtosis(ret_series, bias=False))
        except Exception:
            enriched_stats["skewness"] = float(pd.Series(ret_series).skew())
            enriched_stats["kurtosis"] = float(pd.Series(ret_series).kurt())
        enriched_stats["VaR_95"] = float(np.percentile(ret_series, 5))
        enriched_stats["VaR_99"] = float(np.percentile(ret_series, 1))

    # 4) metrics.json (fusion wf + enriched)
    metrics = dict(wf)
    metrics.update(enriched_stats)
    mpath = os.path.join(base_reports_dir, "metrics.json")
    _write_json(mpath, metrics)
    created.append(mpath)

    # 5) Attribution proxy (corr abs vs target)
    attr_lines: List[str] = []
    if not df.empty:
        target_col = "label_fwd12" if "label_fwd12" in df.columns else ("ret_1" if "ret_1" in df.columns else None)
        if target_col:
            corr = {}
            target = pd.to_numeric(df[target_col], errors="coerce")
            for c in df.columns:
                if c in ("timestamp", target_col):
                    continue
                try:
                    corr[c] = abs(pd.to_numeric(df[c], errors="coerce").corr(target))
                except Exception:
                    pass
            top = sorted(corr.items(), key=lambda kv: (kv[1] if kv[1] is not None else -1), reverse=True)[:10]
            attr_lines.append("Attribution proxy (top features by |corr| vs target):")
            for k, v in top:
                attr_lines.append(f" - {k}: {v:.4f}")
        else:
            attr_lines.append("No target column found for attribution.")
    else:
        attr_lines.append("No data available for attribution.")
    apath = os.path.join(base_reports_dir, "attribution.txt")
    _write_text(apath, "\n".join(attr_lines))
    created.append(apath)

    # 6) Analyse de risque (texte)
    risk_lines: List[str] = []
    if enriched_stats:
        risk_lines.append("Risk analysis (strategy proxy):")
        risk_lines.append(f"- CAGR: {enriched_stats.get('cagr', 0.0):.4%}")
        risk_lines.append(f"- Ann. Vol: {enriched_stats.get('ann_vol', 0.0):.4%}")
        risk_lines.append(f"- Sharpe: {enriched_stats.get('sharpe', 0.0):.2f}")
        risk_lines.append(f"- Sortino: {enriched_stats.get('sortino', 0.0):.2f}")
        risk_lines.append(f"- Max Drawdown: {enriched_stats.get('max_drawdown', 0.0):.2%}")
        risk_lines.append(f"- Calmar: {enriched_stats.get('calmar', 0.0):.2f}")
        risk_lines.append(f"- VaR 95%: {enriched_stats.get('VaR_95', 0.0):.4%}")
        risk_lines.append(f"- VaR 99%: {enriched_stats.get('VaR_99', 0.0):.4%}")
        risk_lines.append(f"- Skewness: {enriched_stats.get('skewness', 0.0):.3f}")
        risk_lines.append(f"- Kurtosis: {enriched_stats.get('kurtosis', 0.0):.3f}")
    else:
        risk_lines.append("Insufficient data to compute risk metrics.")
    rpath = os.path.join(base_reports_dir, "risk.txt")
    _write_text(rpath, "\n".join(risk_lines))
    created.append(rpath)

    # 7) Visuels (remplacent 2 fichiers texte pour rester ≤ 10)
    if ret_series is not None and len(ret_series) > 0:
        created += _save_equity_and_hist(ret_series, base_reports_dir)

    # 8) Rapport consolidé
    md_lines: List[str] = []
    md_lines.append("# Institutional Analysis Report\n")
    md_lines.append("## Global Metrics\n")
    md_lines.append(f"- PnL: **{wf.get('pnl', 0)}**")
    md_lines.append(f"- Sharpe-like: **{wf.get('sharpe_like', 0)}**")
    md_lines.append(f"- Trades: **{wf.get('trades', 0)}**")
    md_lines.append(f"- Bars: **{wf.get('bars', 0)}**")
    md_lines.append(f"- Windows: **{wf.get('windows', 0)}**")
    md_lines.append(f"- Risk status: **{wf.get('risk_status', 'n/a')}**\n")

    if enriched_stats:
        md_lines.append("## Annualized Performance\n")
        md_lines.append(f"- CAGR: **{enriched_stats.get('cagr', 0.0):.2%}**")
        md_lines.append(f"- Annualized Volatility: **{enriched_stats.get('ann_vol', 0.0):.2%}**")
        md_lines.append(f"- Sharpe: **{enriched_stats.get('sharpe', 0.0):.2f}**")
        md_lines.append(f"- Sortino: **{enriched_stats.get('sortino', 0.0):.2f}**")
        md_lines.append(f"- Max Drawdown: **{enriched_stats.get('max_drawdown', 0.0):.2%}**")
        md_lines.append(f"- Calmar: **{enriched_stats.get('calmar', 0.0):.2f}**")
        md_lines.append(f"- VaR 95%: **{enriched_stats.get('VaR_95', 0.0):.2%}**")
        md_lines.append(f"- VaR 99%: **{enriched_stats.get('VaR_99', 0.0):.2%}**")
        md_lines.append(f"- Skewness: **{enriched_stats.get('skewness', 0.0):.3f}**")
        md_lines.append(f"- Kurtosis: **{enriched_stats.get('kurtosis', 0.0):.3f}**\n")

    if ret_series is not None and len(ret_series) > 0:
        md_lines.append("## Visuals\n")
        md_lines.append("- `equity_curve.png` — Equity curve")
        md_lines.append("- `returns_hist.png` — Returns distribution\n")

    md_lines.append("> Note: ce pack de rapports reste ≤ 10 fichiers (inclut les summary & key_metrics).")
    md_path = os.path.join(base_reports_dir, "instit_report.md")
    _write_text(md_path, "\n".join(md_lines))
    created.append(md_path)

    return created
