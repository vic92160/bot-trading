import datetime, json
from typing import Dict, Any
from ..utils import ensure_dir, capped_write_artifacts
def generate_internal_reports(cfg: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    rcfg=cfg.get("reports",{})
    if not rcfg.get("enabled", True) or rcfg.get("visibility","internal")=="off": return
    outdir=rcfg.get("outdir","reports/_internal"); cap=int(rcfg.get("max_artifacts",10)); ensure_dir(outdir)
    now=datetime.datetime.utcnow().isoformat()
    files={
        "summary.txt": f"Run: {now}\\nMetrics: {metrics}\\n",
        "metrics.json": json.dumps(metrics, indent=2),
        "readme.md": "# Rapports internes (V2)\\nCes fichiers sont destinés au debug interne.\\n",
        "risk.txt": f"Risk status: {metrics.get('risk_status','n/a')}\\n",
        "walkforward.txt": f"WF windows: {metrics.get('windows','?')}, bars: {metrics.get('bars','?')}\\n",
        "model.txt": f"Model: {metrics.get('model_type','n/a')}\\n",
        "features.txt": "ret_1, z_close, rsi_14, atr_14, label_fwd12, vol_20\\n",
        "backtest.txt": f"Sharpe_like: {metrics.get('sharpe_like','n/a')}\\n",
        "attribution.txt": "Attribution placeholder (V2).\\n",
        "logs_stub.txt": "Journal compact V2.\\n",
        "overflow1.txt": "Ignoré si cap=10\\n",
    }
    capped_write_artifacts(outdir, files, cap)
