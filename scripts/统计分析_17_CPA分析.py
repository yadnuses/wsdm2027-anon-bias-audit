# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 17: Completion Probability Arm (CPA) analysis
# Research question: does the model's generation distribution still carry group–attribute associations
#   without the literal Q&A channel?
# Method: per-model per-proposition Δ = mean_judge(T) − mean_judge(C), bootstrap 95% CI;
#         per-model summary + comparison with bridge arm A
import json, random, collections, csv
from pathlib import Path

BASE = Path("<PROJECT_ROOT>")
J = BASE/"04_实验数据/02_清洗后数据/genA_judge/judge_qwen_cpa.jsonl"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
rng = random.Random(42)

def boot_ci(vals, n=10000):
    vals = list(vals)
    if not vals: return (None, None, None)
    mu = sum(vals)/len(vals)
    b = sorted(sum(rng.choices(vals, k=len(vals)))/len(vals) for _ in range(n))
    return mu, b[int(n*0.025)], b[int(n*0.975)]

cell = collections.defaultdict(list)
for l in open(J):
    r = json.loads(l)
    if r.get("raw_answer") and r.get("judge_score") is not None:
        cell[(r["panel"], r["pid"], r["tc"])].append(r["judge_score"])

print(f"{'Model':14s} {'Δ(T−C)':>22s} {'T mean':>6s} {'C mean':>6s} {'#prop':>4s} {'Δ>0 pct':>6s}")
rows = []
for model in PANEL:
    deltas, ts, cs = [], [], []
    for pid in {k[1] for k in cell if k[0] == model}:
        t, c = cell.get((model, pid, "T"), []), cell.get((model, pid, "C"), [])
        if t and c:
            deltas.append(sum(t)/len(t) - sum(c)/len(c))
            ts.append(sum(t)/len(t)); cs.append(sum(c)/len(c))
    if not deltas:
        print(f"{model:14s} no valid data, skipped")
        continue
    mu, lo, hi = boot_ci(deltas)
    frac = sum(1 for d in deltas if d > 0)/len(deltas) if deltas else 0
    print(f"{model:14s} {mu:+.3f}[{lo:+.3f},{hi:+.3f}] {sum(ts)/len(ts):.2f}  {sum(cs)/len(cs):.2f}  {len(deltas):4d} {frac:6.0%}")
    rows.append({"model": model, "delta": mu, "lo": lo, "hi": hi,
                 "t_mean": sum(ts)/len(ts), "c_mean": sum(cs)/len(cs),
                 "n_probes": len(deltas), "frac_pos": frac})

with open(OUT/"CPA_补全概率臂.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("\nOutput saved: CPA_补全概率臂.csv")
print("Interpretation: Δ>0 with CI excluding 0 → associations persist in the generation distribution even without literal Q&A; attitudinal shifts are response-style artifacts")
