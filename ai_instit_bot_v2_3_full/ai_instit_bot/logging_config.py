import logging, os
from typing import Optional
def setup_logging(level: Optional[str] = None) -> None:
    lvl = (level or os.environ.get("LOGLEVEL") or "INFO").upper()
    logging.basicConfig(level=getattr(logging, lvl, logging.INFO),
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
