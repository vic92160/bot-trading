import logging
from typing import Dict, Any
log = logging.getLogger("risk.core")

def apply_risk_guards(metrics: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simple risk gate:
    - pause if Sharpe (annualized) < 0
    - pause if PnL < -2% (index points)
    """
    status = "OK"
    if metrics.get("sharpe_like", 0.0) < 0:
        status = "PAUSE"
    if metrics.get("pnl", 0.0) < -2.0:
        status = "PAUSE"
    return {"status": status}
