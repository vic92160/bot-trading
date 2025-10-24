
# run_pipeline.py (v2.4.5 hotfix)
# - train_model reads target from cfg['features']['target'] if provided.
import argparse, glob, logging, os, subprocess, sys, json
import numpy as np, pandas as pd, lightgbm as lgb
from ai_instit_bot.utils import load_yaml, simple_summary_console
from ai_instit_bot.features.build import build_features
from ai_instit_bot.validation.walkforward import run_walkforward_with_stress
from ai_instit_bot.reports.analysis import generate_internal_analysis

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("pipeline")

def run_download(cfg_path: str, force: bool = False):
    cmd = [sys.executable, "-m", "scripts.run_download", "--config", cfg_path]
    if force: cmd.append("--force")
    log.info("Démarrage du téléchargement : %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    log.info("Téléchargement terminé.")

def run_features(cfg: dict):
    log.info("Construction des features...")
    res = build_features(cfg)
    simple_summary_console("Features built", {"count": len(res.get("features", []))})

def _normalize_symbols(df: pd.DataFrame) -> pd.DataFrame:
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str).str.replace("_", "/", regex=False)
    return df

def train_model(cfg: dict):
    log.info("Entraînement du modèle...")
    feats_dir = cfg.get("features", {}).get("outdir", "features")
    files = glob.glob(os.path.join(feats_dir, "*.parquet"))
    if not files:
        raise RuntimeError("Aucun fichier de features trouvé.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = _normalize_symbols(df).sort_values(["symbol","timestamp"]).reset_index(drop=True)

    numeric = df.select_dtypes(include=["number"]).copy()
    target = cfg.get("features", {}).get("target", "ret_1")
    if target not in numeric.columns:
        raise RuntimeError(f"Colonne cible '{target}' absente.")
    na_rate = numeric.isna().mean()
    keep = [c for c in numeric.columns if c != target and na_rate.get(c,0.0) <= 0.5]
    var = numeric[keep].fillna(0.0).var()
    keep = [c for c in keep if var.get(c,0.0) > 1e-10]

    y = numeric[target].astype("float64").values
    X = numeric[keep].astype("float64").fillna(0.0).values

    # Time decay weights
    halflife_days = cfg.get("training", {}).get("time_decay_halflife_days", 180)
    bars_per_day = 24 if str(cfg.get("timeframe","1h")).endswith("h") else 96
    halflife_bars = max(50, int(halflife_days * bars_per_day))
    w = np.exp(-np.arange(len(y))[::-1] * (0.693 / halflife_bars)).astype("float64")

    params = dict(objective="regression", metric="rmse", learning_rate=0.05,
                  num_leaves=127, max_depth=-1, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=5, verbose=-1)
    if cfg.get("training", {}).get("device", "cpu") == "gpu":
        params["device_type"] = "gpu"

    train = lgb.Dataset(X, label=y, weight=w, feature_name=keep)
    model = lgb.train(params, train, num_boost_round=cfg.get("training", {}).get("num_boost_round", 1200))

    os.makedirs("models", exist_ok=True)
    model.save_model("models/ensemble_v2.json")
    with open("models/ensemble_v2.features.json","w",encoding="utf-8") as f:
        json.dump({"features": keep}, f, indent=2)

    simple_summary_console("Model trained", {"rows": int(len(y)), "features": int(X.shape[1])})
    log.info("Modèle LightGBM sauvegardé → models/ensemble_v2.json ; features → models/ensemble_v2.features.json")

def run_backtest(cfg: dict):
    log.info("Backtest walk-forward...")
    metrics = run_walkforward_with_stress(cfg)
    simple_summary_console("Backtest done", metrics)

def run_internal_reports(cfg: dict, max_files: int = 10):
    created = generate_internal_analysis(cfg, max_files=max(1, min(10, int(max_files))))
    log.info("Analyses internes générées (%d) → backtests/analysis", len(created))
    for p in created:
        log.info(" - %s", p)

def main():
    ap = argparse.ArgumentParser(description="Pipeline E2E AI Instit Bot")
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", default="all", choices=["all","download","features","train","backtest"])
    ap.add_argument("--no_reports", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--max-analysis-files", type=int, default=10)
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    if args.mode in ("all","download"):
        if args.skip_download: log.info("Téléchargement ignoré (--skip-download).")
        else: run_download(args.config, force=args.force_download)

    if args.mode in ("all","features"):
        run_features(cfg)

    if args.mode in ("all","train"):
        train_model(cfg)

    if args.mode in ("all","backtest"):
        run_backtest(cfg)

    if not args.no_reports and args.mode in ("all","backtest"):
        run_internal_reports(cfg, max_files=args.max_analysis_files)

if __name__ == "__main__":
    main()
