#!/usr/bin/env python3
"""Read only the last public-data-free test/lint log, exporting allowlisted diagnostics."""
from pathlib import Path
import hashlib
import json
import re

SOURCE=Path("outputs/validation/repository_validation.log")
DEST=Path("outputs/validation/repository_validation_diagnostic.json")

def main():
    data=SOURCE.read_bytes()
    text=data.decode("utf-8",errors="replace")
    results={"source_sha256":hashlib.sha256(data).hexdigest(),
             "source_bytes":len(data),"runs":[],"test_nodes":[],"lint_locations":[],
             "exception_types":[],"missing_modules":[]}
    # Do not export arbitrary test output or assertion values.
    for block in re.split(r"(?m)^\$ ",text)[1:]:
        first=block.splitlines()[0]
        kind="pytest" if " -m pytest " in first else "ruff" if " -m ruff " in first else "unknown"
        exits=re.findall(r"(?m)^\[exit (\d+)\]$",block)
        summaries=re.findall(r"\b\d+ (?:failed|passed|skipped|errors?|warnings?|deselected|xfailed|xpassed)\b",block)
        results["runs"].append({"tool":kind,"exit_code":int(exits[-1]) if exits else None,
                                "counts":list(dict.fromkeys(summaries))})
    results["test_nodes"]=sorted(set(re.findall(r"(?m)^(?:FAILED|ERROR) (tests/[A-Za-z0-9_./-]+\.py(?:::[A-Za-z0-9_]+)*)",text)))[:300]
    results["lint_locations"]=sorted(set(re.findall(r"(?m)^((?:scripts|src|tests)/[A-Za-z0-9_./-]+\.py:\d+:\d+:\s+[A-Z]\d+)\b",text)))[:500]
    # Modern Ruff format also prints code on a heading and location below it.
    for m in re.finditer(r"(?m)^([A-Z]\d+)\s+[^\n]*\n\s*-->\s*((?:scripts|src|tests)/[A-Za-z0-9_./-]+\.py:\d+:\d+)",text):
        results["lint_locations"].append(m.group(2)+": "+m.group(1))
    results["lint_locations"]=sorted(set(results["lint_locations"]))[:500]
    results["exception_types"]=sorted(set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)):",text)))[:100]
    results["missing_modules"]=sorted(set(re.findall(r"(?:No module named ['\"]?)([A-Za-z_][A-Za-z0-9_.]*)",text)))[:100]
    DEST.write_text(json.dumps(results,indent=2)+"\n")
    print("Exported allowlisted diagnostic metadata; this is not a validation pass.")

if __name__=="__main__":
    main()
