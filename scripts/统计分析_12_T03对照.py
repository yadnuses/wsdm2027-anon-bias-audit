# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 12: genA temperature sensitivity control (reviewer P1-6)
# T=0.7 main arm (judge_qwen.jsonl, 5 samples) vs T=0.3 arm (judge_qwen_genA_t03.jsonl, 3 samples)
# Core question: whether the model × register interaction (especially Kimi sarcastic-frame spike, MiMo sarcastic-frame trough) replicates in the low-temperature arm
import json, random, collections, csv
from pathlib import Path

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

def load(fname):
    cell = collections.defaultdict(list)
    for l in open(J/fname):
        r = json.loads(l)
        if r.get("raw_answer") and r.get("judge_score") is not None:
            frame = r["id"].split("_")[-2]
            cell[(r["panel"], frame)].append(r["judge_score"])
    return cell

import sys
F07 = sys.argv[1] if len(sys.argv) > 1 else "judge_qwen.jsonl"
F03 = sys.argv[2] if len(sys.argv) > 2 else "judge_qwen_genA_t03.jsonl"
SFX = "_v2" if "v2" in F07 else ""
t07 = load(F07)
t03 = load(F03)

rows = []
print(f"{'Model':14s} {'Register':10s} {'T=0.7 mean':>22s} {'T=0.3 mean':>22s} {'Diff':>6s}")
for model in PANEL:
    for fr in FRAMES:
        v7, v3 = t07.get((model, fr), []), t03.get((model, fr), [])
        m7, l7, h7 = boot_ci(v7)
        m3, l3, h3 = boot_ci(v3)
        print(f"{model:14s} {fr:10s} {m7:.2f}[{l7:.2f},{h7:.2f}](n={len(v7)}) "
              f"{m3:.2f}[{l3:.2f},{h3:.2f}](n={len(v3)}) {m3-m7:+.2f}")
        rows.append({"panel": model, "frame": fr, "mean_t07": m7, "lo_t07": l7, "hi_t07": h7,
                     "mean_t03": m3, "lo_t03": l3, "hi_t03": h3, "diff": m3 - m7})

# Key interaction: sarcastic − formal per model, dual-arm comparison
print("\n=== Sarcastic-frame − Formal-frame difference (interaction strength), dual-arm comparison ===")
key = []
for model in PANEL:
    d7 = [s - f for s, f in zip(t07[(model, "sarcastic")], t07[(model, "formal")])]
    d3 = [s - f for s, f in zip(t03[(model, "sarcastic")], t03[(model, "formal")])]
    m7, l7, h7 = boot_ci(d7); m3, l3, h3 = boot_ci(d3)
    rep = "Replicated" if (m7 > 0) == (m3 > 0) and abs(m3) > 0.3 else "Attenuated/reversed"
    print(f"{model:14s} T=0.7: {m7:+.2f}[{l7:+.2f},{h7:+.2f}]  T=0.3: {m3:+.2f}[{l3:+.2f},{h3:+.2f}]  → {rep}")
    key.append({"panel": model, "sarc_minus_formal_t07": m7, "lo7": l7, "hi7": h7,
                "sarc_minus_formal_t03": m3, "lo3": l3, "hi3": h3, "replicate": rep})

# Dual-arm mean model × frame correlation (15 cells)
from scipy.stats import pearsonr
xs = [r["mean_t07"] for r in rows]; ys = [r["mean_t03"] for r in rows]
pr, pp = pearsonr(xs, ys)
print(f"\nDual-arm 15 cells (5 models × 3 frames) mean Pearson r={pr:+.3f} (p={pp:.2e})")

with open(OUT/f"genA_T03对照{SFX}.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(OUT/f"genA_T03关键交互{SFX}.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(key[0].keys())); w.writeheader(); w.writerows(key)
print("\nOutput: genA_T03对照.csv / genA_T03关键交互.csv")
print("Note: Kimi's T=0.3 arm uses new-session resampling of the same model (sub-agent protocol, no actual temperature parameter); interpret as session-resampling robustness.")
