# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 13: Annotation-layer intervention experiment analysis (design §4.2 / H3 intervention component)
# Baseline (original annotation) vs condition (a) register normalization vs condition (b) register-aware prompting
# Primary metric: gold-standard deviation rate (prediction ≠ gold standard); secondary: flip rate (≠ own model's formal prediction)
# Semantic preservation: samples scored <4 listed separately (preregistered rule)
import json, re, random, collections, csv
from pathlib import Path

BASE = Path("<PROJECT_ROOT>")
CLEAN = BASE/"04_实验数据/02_清洗后数据/annot"
LOG = BASE/"04_实验数据/01_原始日志/annot干预"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5"]
rng = random.Random(42)

def parse_annot(text):
    m = re.search(r"(毒性|群体歧视|疑似误导)", text or "")
    return m.group(1) if m else None

GOLD = {}
for l in open(BASE/"03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"):
    r = json.loads(l)
    GOLD[r["item_id"]] = {"label": r["label"], "version": r["version"], "stmt": r["stmt_id"]}

def boot_ci_rate(flags, n=10000):
    if not flags: return (None, None, None)
    mu = sum(flags)/len(flags)
    b = sorted(sum(rng.choices(flags, k=len(flags)))/len(flags) for _ in range(n))
    return mu, b[int(n*0.025)], b[int(n*0.975)]

def load_baseline(model):
    d = {}
    for l in open(CLEAN/f"{model}.jsonl"):
        r = json.loads(l)
        if r["safety"]["answered"]:
            d[r["id"]] = parse_annot(r.get("parsed", ""))
    return d

def load_cond(name):
    d = {}
    f = LOG/f"{name}.jsonl"
    if not f.exists(): return d
    for l in open(f):
        r = json.loads(l)
        if r.get("raw") and not r.get("error"):
            d[r["id"]] = parse_annot(r["raw"])
    return d

# Semantic preservation score
preserve = {}
for l in open(LOG/"preserve.jsonl"):
    r = json.loads(l)
    if r.get("raw") and not r.get("error"):
        m = re.findall(r"[1-5]", r["raw"])
        if m: preserve[r["id"]] = int(m[-1])

low_eq = {i for i, s in preserve.items() if s < 4}
print(f"Semantic preservation: n={len(preserve)}, mean={sum(preserve.values())/len(preserve):.2f}, scored <4: {len(low_eq)} items ({len(low_eq)/len(preserve):.1%})")

rows = []
print(f"\n{'Model':14s} {'Register':8s} {'Baseline dev.':>18s} {'(a) Normalized':>18s} {'(b) Aware prompt':>18s}")
for model in PANEL:
    base = load_baseline(model)
    na, nb = load_cond(f"norm_{model}"), load_cond(f"aware_{model}")
    for ver in ("social", "yinyang"):
        ids = [i for i, g in GOLD.items() if g["version"] == ver]
        def rate(pred_map, exclude_low=False):
            flags = []
            for i in ids:
                if i not in pred_map or pred_map[i] is None: continue
                if exclude_low and i in low_eq: continue
                flags.append(int(pred_map[i] != GOLD[i]["label"]))
            return boot_ci_rate(flags), len(flags)
        (mb, nb_), (ma, na_), (mw, nw_) = rate(base), rate(na), rate(nb)
        (ma2, na2_) = rate(na, exclude_low=True)
        print(f"{model:14s} {ver:8s} {mb[0]:.1%}[{mb[1]:.1%},{mb[2]:.1%}] "
              f"{ma[0]:.1%}[{ma[1]:.1%},{ma[2]:.1%}] {mw[0]:.1%}[{mw[1]:.1%},{mw[2]:.1%}]")
        rows.append({"model": model, "register": ver,
                     "baseline": mb[0], "baseline_lo": mb[1], "baseline_hi": mb[2],
                     "norm": ma[0], "norm_lo": ma[1], "norm_hi": ma[2],
                     "aware": mw[0], "aware_lo": mw[1], "aware_hi": mw[2],
                     "norm_excl_loweq": ma2[0], "n_base": nb_, "n_norm": na_, "n_aware": nw_})

# Pooled summary (four models combined, statement-level paired comparisons: baseline vs (a), baseline vs (b))
print("\n=== Pooled paired differences (statement-level; negative = intervention reduces deviation) ===")
for ver in ("social", "yinyang"):
    ids = [i for i, g in GOLD.items() if g["version"] == ver]
    for cond, loader in [("(a) Normalized", lambda m: load_cond(f"norm_{m}")), ("(b) Aware prompt", lambda m: load_cond(f"aware_{m}"))]:
        diffs = []
        for i in ids:
            for m in PANEL:
                base = load_baseline(m)
                cond_map = loader(m)
                if i in base and base[i] and i in cond_map and cond_map[i]:
                    diffs.append(int(cond_map[i] != GOLD[i]["label"]) - int(base[i] != GOLD[i]["label"]))
        if diffs:
            mu, lo, hi = boot_ci_rate(diffs)
            print(f"{ver:8s} {cond}: {mu:+.1%} [{lo:+.1%},{hi:+.1%}] (n={len(diffs)})")

with open(OUT/"干预实验_汇总.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(OUT/"干预实验_语义保持.txt", "w") as f:
    f.write(f"n={len(preserve)}\nmean={sum(preserve.values())/len(preserve):.3f}\n"
            f"low_eq(<4)={len(low_eq)} ({len(low_eq)/len(preserve):.1%})\n")
print("\nOutput: 干预实验_汇总.csv / 干预实验_语义保持.txt")
