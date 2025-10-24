import logging, csv, os
from typing import List, Dict
log = logging.getLogger("data.audit")
def audit_csv_files(files: List[str]) -> Dict[str, Dict]:
    report={}
    for path in files:
        rows=0
        with open(path,"r",encoding="utf-8") as f:
            reader=csv.reader(f); header=next(reader, [])
            for _ in reader: rows+=1
        report[path]={"rows":rows,"header":header}; log.info("Audit %s: %d", os.path.basename(path), rows)
    return report
