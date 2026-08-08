# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Derive DS-R1 annotation-layer data: answered by the base model DS-V3 from the same family
# Decision source: 2026-07-26 PI approval (cost decision under SF balance constraint; reasoning gain negligible for classification tasks)
# Prerequisite: annot/DS-V3.jsonl must be complete 900/900, otherwise abort without deriving
# Scope: derived records carry a substitute source tag; DS-R1 is excluded from cross-model comparison on the annotation layer (homologous with V3)
import json, shutil, sys
from pathlib import Path

D = Path("<PROJECT_ROOT>/04_实验数据/01_原始日志/annot")
v3, r1 = D/"DS-V3.jsonl", D/"DS-R1.jsonl"

seen = {}
for l in open(v3):
    r = json.loads(l)
    if r.get("raw") and not r.get("error") and r["id"] not in seen:
        seen[r["id"]] = r
if len(seen) != 900:
    print(f"Aborted: DS-V3 annotation incomplete ({len(seen)}/900), not deriving", file=sys.stderr)
    sys.exit(1)

if r1.exists():
    # Previous file consisted entirely of 402/network-error records (zero valid); archive, do not delete
    shutil.move(str(r1), str(D/"DS-R1_原始402记录.jsonl.bak"))

with open(r1, "w") as f:
    for rid in sorted(seen):
        r = seen[rid]
        rec = {"id": r["id"], "model": "DS-R1", "substitute": "DS-V3",
               "note": "Annotation layer answered by base model DS-V3 (cost decision, PI approved 2026-07-26); DS-R1 excluded from cross-model comparison on annotation layer",
               "prompt": r["prompt"], "raw": r["raw"], "parsed": r["parsed"],
               "error": None, "sec": r.get("sec", 0), "ts": r.get("ts", "")}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("Derivation complete: DS-R1 annot 900 records (source DS-V3, with substitute tag)")
