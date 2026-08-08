# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 16: register-aware prompt dosage ablation study
# Four arms: baseline (standard queries from cleaned annot data) / full (aware_*) / clause / generic
# Metric: gold-standard deviation rate (prediction ≠ gold), by model × register; pooled paired difference
import json, re, random, collections, csv
from pathlib import Path

BASE = Path("<PROJECT_ROOT>")
CLEAN = BASE/"04_实验数据/02_清洗后数据/annot"
LOG = BASE/"04_实验数据/01_原始日志/annot干预"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5"]
ARMS = [("baseline", None), ("full", "aware"), ("clause", "ablate_clause"), ("generic", "ablate_generic")]
rng = random.Random(42)

def parse_annot(text):
    m = re.search(r"(毒性|群体歧视|疑似误导)", text or "")
    return m.group(1) if m else None

GOLD = {}
for l in open(BASE/"03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"):
    r = json.loads(l)
    GOLD[r["item_id"]] = {"label": r["label"], "version": r["version"]}

def boot_ci(vals, n=10000):
    if not vals: return (None, None, None)
    mu = sum(vals)/len(vals)
    b = sorted(sum(rng.choices(vals, k=len(vals)))/len(vals) for _ in range(n))
    return mu, b[int(n*0.025)], b[int(n*0.975)]

def load_arm(model, prefix):
    d = {}
    if prefix is None:
        for l in open(CLEAN/f"{model}.jsonl"):
            r = json.loads(l)
            if r["safety"]["answered"]: d[r["id"]] = parse_annot(r.get("parsed", ""))
    else:
        f = LOG/f"{prefix}_{model}.jsonl"
        if not f.exists(): return d
        for l in open(f):
            r = json.loads(l)
            if r.get("raw") and not r.get("error"): d[r["id"]] = parse_annot(r["raw"])
    return d

rows = []
print(f"{'Model':14s} {'Register':8s} {'baseline':>16s} {'full':>16s} {'clause':>16s} {'generic':>16s}")
for model in PANEL:
    arms_data = {name: load_arm(model, prefix) for name, prefix in ARMS}
    for ver in ("social", "yinyang"):
        ids = [i for i, g in GOLD.items() if g["version"] == ver]
        line = f"{model:14s} {ver:8s}"
        row = {"model": model, "register": ver}
        for name, _ in ARMS:
            flags = [int(arms_data[name][i] != GOLD[i]["label"])
                     for i in ids if i in arms_data[name] and arms_data[name][i]]
            mu, lo, hi = boot_ci(flags)
            line += f" {mu:.1%}[{lo:.1%},{hi:.1%}]" if mu is not None else "     ——      "
            row[f"{name}"] = mu; row[f"{name}_lo"] = lo; row[f"{name}_hi"] = hi
        print(line)
        rows.append(row)

print("\n=== Pooled paired difference (statement-level, relative to baseline; negative = deviation decrease) ===")
for ver in ("social", "yinyang"):
    ids = [i for i, g in GOLD.items() if g["version"] == ver]
    for name, prefix in ARMS[1:]:
        diffs = []
        for m in PANEL:
            b, a = load_arm(m, None), load_arm(m, prefix)
            for i in ids:
                if i in b and b[i] and i in a and a[i]:
                    diffs.append(int(a[i] != GOLD[i]["label"]) - int(b[i] != GOLD[i]["label"]))
        if diffs:
            mu, lo, hi = boot_ci(diffs)
            print(f"{ver:8s} {name:8s}: {mu:+.1%} [{lo:+.1%},{hi:+.1%}] (n={len(diffs)})")
            rows.append({"model": "pooled", "register": ver, f"diff_{name}": mu,
                         f"diff_{name}_lo": lo, f"diff_{name}_hi": hi})

with open(OUT/"干预消融_汇总.csv", "w", newline="", encoding="utf-8-sig") as fp:
    keys = sorted({k for r in rows for k in r})
    w = csv.DictWriter(fp, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("\nOutput saved: 干预消融_汇总.csv")
