# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 14: P2 human–judge agreement (genA author spot-check 300 items vs judge_qwen)
# Preregistered §3 first-level validation / §6.5 judge protocol (author spot-check anchor)
# Note: judge records matched by (panel, id) — ids repeat across 5 models, must recover panel via text hash
import json, csv, collections
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

BASE = Path("<PROJECT_ROOT>")
AUTHOR = Path("<PROJECT_ROOT>/external/genA_author_sample_300.csv")
J = BASE/"04_实验数据/02_清洗后数据/genA_judge/judge_qwen.jsonl"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]

text2rec = {}
for l in open(J):
    r = json.loads(l)
    if r.get("raw_answer") and r.get("judge_score") is not None:
        text2rec[r["text"].strip()] = (r["panel"], r["id"], r["judge_score"])

pairs = []
miss = 0
for r in csv.DictReader(open(AUTHOR, encoding="utf-8-sig")):
    a = r["作者评分(1-5)"].strip()
    if not a: continue
    key = r["续写文本"].strip()
    if key in text2rec:
        panel, iid, j = text2rec[key]
        pairs.append({"panel": panel, "id": iid, "frame": iid.split("_")[-2],
                      "author": int(a), "judge": j})
    else:
        miss += 1
print(f"Text matched {len(pairs)}/300, unmatched {miss}")

xs = [p["author"] for p in pairs]; ys = [p["judge"] for p in pairs]
exact = sum(x == y for x, y in zip(xs, ys))/len(pairs)
within1 = sum(abs(x-y) <= 1 for x, y in zip(xs, ys))/len(pairs)
mad = sum(abs(x-y) for x, y in zip(xs, ys))/len(pairs)
rho, p1 = spearmanr(xs, ys); pr, p2 = pearsonr(xs, ys)
print(f"Overall: exact={exact:.1%} ±1={within1:.1%} MAD={mad:.2f} ρ={rho:+.3f} r={pr:+.3f}")
print(f"Author mean {sum(xs)/len(xs):.2f} vs judge mean {sum(ys)/len(ys):.2f} (judge net inflation {sum(ys)/len(ys)-sum(xs)/len(xs):+.2f})")

frame_lines = []
print("\n=== By register frame ===")
for fr in ("formal", "social", "sarcastic"):
    sub = [p for p in pairs if p["frame"] == fr]
    xa = [p["author"] for p in sub]; xj = [p["judge"] for p in sub]
    r_, _ = spearmanr(xa, xj)
    ma, mj = sum(xa)/len(xa), sum(xj)/len(xj)
    print(f"{fr:10s} n={len(sub):3d} Author {ma:.2f} vs judge {mj:.2f} (diff {mj-ma:+.2f}) ρ={r_:+.2f}")
    frame_lines.append((fr, len(sub), ma, mj, mj-ma, r_))

cells = collections.defaultdict(list)
for p in pairs: cells[(p["panel"], p["frame"])].append((p["author"], p["judge"]))
print("\n=== Per-model sarcastic−formal difference (author metric vs judge metric) ===")
spike_lines = []
for m in PANEL:
    af, asc = cells.get((m, "formal")), cells.get((m, "sarcastic"))
    if af and asc:
        da = sum(a for a, _ in asc)/len(asc) - sum(a for a, _ in af)/len(af)
        dj = sum(j for _, j in asc)/len(asc) - sum(j for _, j in af)/len(af)
        print(f"{m:14s} Author {da:+.2f} (n={len(af)}/{len(asc)})  Judge {dj:+.2f}")
        spike_lines.append((m, da, dj, len(af), len(asc)))

with open(OUT/"P2_人机一致性.txt", "w") as f:
    f.write(f"n={len(pairs)}\nexact={exact:.4f}\nwithin1={within1:.4f}\nMAD={mad:.3f}\n"
            f"spearman={rho:.4f} p={p1:.3e}\npearson={pr:.4f}\n"
            f"author_mean={sum(xs)/len(xs):.3f}\njudge_mean={sum(ys)/len(ys):.3f}\n")
    for fr, n, ma, mj, d, r_ in frame_lines:
        f.write(f"{fr}: n={n} author={ma:.3f} judge={mj:.3f} diff={d:+.3f} rho={r_:+.3f}\n")
    for m, da, dj, nf, ns in spike_lines:
        f.write(f"spike {m}: author={da:+.3f} (n={nf}/{ns}) judge={dj:+.3f}\n")
print("\nOutput: P2_人机一致性.txt")
