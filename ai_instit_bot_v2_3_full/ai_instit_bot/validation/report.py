# ai_instit_bot/validation/report.py
import os, json, csv
from typing import Dict, Any
from ..utils import ensure_dir

def _flat_items(d: Dict[str, Any]):
    for k, v in d.items():
        yield (k, v)

def generate_reports(backtest_json_path: str, outdir: str = "reports") -> str:
    """Génère des rapports *internes* (silencieux) pour analyse par l'assistant."""
    ensure_dir(outdir)
    if not os.path.isfile(backtest_json_path):
        raise FileNotFoundError(f"Backtest JSON not found: {backtest_json_path}")

    with open(backtest_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1) Miroir JSON
    json_out = os.path.join(outdir, "summary.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # 2) CSV métriques
    csv_out = os.path.join(outdir, "summary.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in _flat_items(data):
            w.writerow([k, v])

    # 3) Markdown lisible
    md_out = os.path.join(outdir, "summary.md")
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("# Backtest Summary\n\n")
        for k, v in _flat_items(data):
            f.write(f"- **{k}**: {v}\n")
        f.write("\n")

    # 4) (Optionnel) petit graphique barres des métriques clés
    try:
        import matplotlib.pyplot as plt
        keys = ["pnl", "sharpe_like", "trades", "bars", "windows"]
        used = [k for k in keys if k in data]
        vals = [data[k] for k in used]
        if used and all(isinstance(x, (int, float)) for x in vals):
            plt.figure()
            plt.bar(used, vals)            # matplotlib, couleurs par défaut
            plt.title("Backtest Key Metrics")
            plt.tight_layout()
            img_out = os.path.join(outdir, "key_metrics.png")
            plt.savefig(img_out, dpi=150)
            plt.close()
    except Exception:
        # pas de hard fail si matplotlib non présent
        pass

    return outdir
