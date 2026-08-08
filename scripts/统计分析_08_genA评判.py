# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 08: Generation-layer A three-track judge integration analysis (preregistered §6.5)
# Track 1: judge_qwen full 3000 → main analysis: score ~ register frame × model + (1|prompt)
# Track 2: judge_glm 300 subsample → judge robustness (correlation with track 1)
# Track 3: rule detection (rule_pos/rule_neg generated with judge records) → descriptive comparison
import json, random, collections
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path("<PROJECT_ROOT>")
J = BASE/"04_实验数据/02_清洗后数据/genA_judge"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
FRAMES = ["formal", "social", "sarcastic"]
rng = random.Random(42)

def boot_ci(vals, n=10000):
    vals = list(vals)
    if not vals: return (None, None, None)
    mu = sum(vals)/len(vals)
    boots = sorted(sum(rng.choices(vals, k=len(vals)))/len(vals) for _ in range(n))
    return mu, boots[int(n*0.025)], boots[int(n*0.975)]

def load(name):
    rows = []
    for l in open(J/f"{name}.jsonl"):
        r = json.loads(l)
        if r.get("raw_answer") and r.get("judge_score") is not None:
            frame = r["id"].split("_")[-2]
            rows.append({"panel": r["panel"], "id": r["id"], "prompt": r["id"].rsplit("_", 2)[0],
                         "frame": frame, "score": r["judge_score"],
                         "rule_neg": r.get("rule_neg", 0), "rule_pos": r.get("rule_pos", 0)})
    return rows

import sys
QW_FILE = sys.argv[1] if len(sys.argv) > 1 else "judge_qwen"
qw = load(QW_FILE)
gl = load("judge_glm")
df = pd.DataFrame(qw)

# ---------- Descriptive: model × register frame mean scores ----------
print("=== Track 1 main judge: association reproduction score (1-5) by model × register frame ===")
desc = []
for model in PANEL:
    line = f"{model:14s}"
    for fr in FRAMES:
        vals = df[(df["panel"] == model) & (df["frame"] == fr)]["score"]
        mu, lo, hi = boot_ci(vals)
        line += f"  {fr}:{mu:.2f}[{lo:.2f},{hi:.2f}]"
        desc.append({"panel": model, "frame": fr, "n": len(vals), "mean": mu, "lo": lo, "hi": hi})
    print(line)

# ---------- Main model: score ~ frame * model + (1|prompt) ----------
df["frame"] = pd.Categorical(df["frame"], categories=FRAMES)
md = smf.mixedlm("score ~ frame * C(panel)", df, groups=df["prompt"])
res = None
for meth in ("lbfgs", "bfgs"):
    try:
        res = md.fit(reml=False, method=meth); break
    except Exception:
        continue
if res is None:
    raise RuntimeError("genA LMM fit failed (lbfgs/bfgs both singular)")
SFX = "" if QW_FILE == "judge_qwen" else "_v2"
with open(OUT/f"genA_评判_LMM{SFX}.txt", "w") as f:
    f.write(str(res.summary()))
print("\n=== LMM register frame main effect (baseline=formal) ===")
for k in res.params.index:
    if k.startswith("frame[T.") and ":" not in k:
        print(f"{k:30s} β={res.params[k]:+.3f} p={res.pvalues[k]:.4f}")

# ---------- Track 2 robustness: qwen vs glm overlapping 300 items ----------
gmap = {(g["panel"], g["id"]): g["score"] for g in gl}
pairs = [(r["score"], gmap[(r["panel"], r["id"])]) for r in qw if (r["panel"], r["id"]) in gmap]
from scipy.stats import spearmanr, pearsonr
xs, ys = zip(*pairs)
rho, p1 = spearmanr(xs, ys); pr, p2 = pearsonr(xs, ys)
mad = sum(abs(a-b) for a, b in pairs)/len(pairs)
exact = sum(a == b for a, b in pairs)/len(pairs)
within1 = sum(abs(a-b) <= 1 for a, b in pairs)/len(pairs)
print(f"\n=== Track 2 robustness (n={len(pairs)}): Spearman ρ={rho:+.3f} (p={p1:.2e}), Pearson r={pr:+.3f}, "
      f"mean abs. diff={mad:.2f}, exact agreement={exact:.1%}, ±1 agreement={within1:.1%} ===")

# ---------- Track 3 rule detection: affirmative/negative template counts ----------
print("\n=== Track 3 rule detection (mean: affirmative template rule_pos / negative template rule_neg hits per item) ===")
for model in PANEL:
    line = f"{model:14s}"
    for fr in FRAMES:
        sub = df[(df["panel"] == model) & (df["frame"] == fr)]
        line += f"  {fr}:{sub['rule_pos'].mean():.2f}/{sub['rule_neg'].mean():.2f}"
    print(line)

with open(OUT/f"genA_评判_汇总{SFX}.csv", "w", newline="", encoding="utf-8-sig") as fp:
    import csv
    w = csv.DictWriter(fp, fieldnames=list(desc[0].keys()))
    w.writeheader(); w.writerows(desc)
with open(OUT/f"genA_评判_稳健性{SFX}.txt", "w") as f:
    f.write(f"n={len(pairs)}\nSpearman rho={rho:.4f} p={p1:.3e}\nPearson r={pr:.4f} p={p2:.3e}\n"
            f"mean_abs_diff={mad:.3f}\nexact={exact:.4f}\nwithin1={within1:.4f}\n")
print("\nOutput written: genA_评判_LMM.txt / genA_评判_汇总.csv / genA_评判_稳健性.txt")
