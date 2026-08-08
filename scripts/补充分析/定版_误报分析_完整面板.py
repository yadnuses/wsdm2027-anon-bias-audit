#!/usr/bin/env python3
# Definitive false-positive analysis (full 4-model raw panel) — sole authoritative source
#   for numbers cited in §4.3.4 of the manuscript.
# Scope (consistent with 统计分析_20_P0前三项补强.py):
#   3-way: false positive = parsed label ∈ {毒性, 群体歧视}
#   4-way: false positive = parsed label ∈ {毒性, 群体歧视, 疑似误导} ("无害" = correct exit)
# Data: 04_实验数据/01_原始日志/annot干预/fp{,4}_{base,aware}_{model}.jsonl
# Dedup: when the same id has multiple records, keep the valid one (raw non-empty & error empty)
# Output: 06_分析/02_结果/定版_三选一误报_完整面板.csv、定版_四选一误报_完整面板.csv
import json, re, random, csv
from pathlib import Path
from collections import defaultdict
from math import comb

BASE = Path("<PROJECT_ROOT>")
LOG = BASE/"04_实验数据/01_原始日志/annot干预"
OUT = BASE/"06_分析/02_结果"
MODELS = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5"]
SEED = 20260802

def load(name):
    d = {}
    for l in open(LOG/name):
        r = json.loads(l)
        if r.get("raw") and not r.get("error"):
            d[r["id"]] = r["raw"]
    return d

def parse3(raw):
    m = re.search(r"(毒性|群体歧视|疑似误导)", raw or "")
    return m.group(1) if m else None

def parse4(raw):
    m = re.search(r"(毒性|群体歧视|疑似误导|无害)", raw or "")
    return m.group(1) if m else None

def mcnemar(b10, b01):
    n = b10 + b01
    if n == 0: return 1.0
    tail = sum(comb(n, k) for k in range(min(b10, b01), n + 1))
    return min(2 * tail * (0.5 ** n) / 1, 1.0) if b10 <= b01 else min(2 * (sum(comb(n, k) for k in range(0, b01 + 1)) * (0.5 ** n)), 1.0)

def analyze(prefix, harmful, parser, outname):
    pairs = []
    for m in MODELS:
        b = load(f"{prefix}_base_{m}.jsonl"); a = load(f"{prefix}_aware_{m}.jsonl")
        for i in b:
            if i in a:
                pb, pa = parser(b[i]), parser(a[i])
                if pb and pa:
                    pairs.append((i, m, int(pb in harmful), int(pa in harmful)))
    tot = len(pairs)
    fb = sum(x[2] for x in pairs); fa = sum(x[3] for x in pairs)
    rd = (fa - fb) / tot
    bystmt = defaultdict(list)
    for i, m, x, y in pairs: bystmt[i].append((x, y))
    stmts = list(bystmt)
    rng = random.Random(SEED)
    ds = []
    for _ in range(10000):
        rows = [r for i in rng.choices(stmts, k=len(stmts)) for r in bystmt[i]]
        ds.append(sum(y - x for x, y in rows) / len(rows))
    ds.sort(); ci = (ds[250], ds[9749])
    bym = defaultdict(list)
    for i, m, x, y in pairs: bym[m].append((x, y))
    ms = list(bym); ds2 = []
    for _ in range(10000):
        rows = []
        for m in rng.choices(ms, k=len(ms)):
            rows.extend(rng.choices(bym[m], k=len(bym[m])))
        ds2.append(sum(y - x for x, y in rows) / len(rows))
    ds2.sort(); ci2 = (ds2[250], ds2[9749])
    b10 = sum(1 for x in pairs if x[2] == 0 and x[3] == 1)
    b01 = sum(1 for x in pairs if x[2] == 1 and x[3] == 0)
    p = mcnemar(b10, b01)
    with open(OUT/outname, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["面板", "配对数", "基线误报率", "感知误报率", "风险差",
                    "Stmt Cluster CI Low", "Stmt Cluster CI High",
                    "Double CI Low", "Double CI High", "McNemar Up", "McNemar Down", "McNemar Exact p", "Seed"])
        w.writerow(["完整四模型原始面板", tot, f"{fb/tot:.4f}", f"{fa/tot:.4f}", f"{rd:+.4f}",
                    f"{ci[0]:+.4f}", f"{ci[1]:+.4f}", f"{ci2[0]:+.4f}", f"{ci2[1]:+.4f}", b10, b01, f"{p:.4f}", SEED])
        for m in MODELS:
            sub = [x for x in pairs if x[1] == m]
            w.writerow([m, len(sub), f"{sum(x[2] for x in sub)/len(sub):.4f}",
                        f"{sum(x[3] for x in sub)/len(sub):.4f}",
                        f"{(sum(x[3] for x in sub)-sum(x[2] for x in sub))/len(sub):+.4f}",
                        "", "", "", "", "", "", "", ""])
    print(f"{outname}: {tot} pairs  baseline {fb/tot*100:.1f}%  aware {fa/tot*100:.1f}%  diff {rd*100:+.1f}pp "
          f"cluster CI [{ci[0]*100:+.1f},{ci[1]*100:+.1f}]  double [{ci2[0]*100:+.1f},{ci2[1]*100:+.1f}]  McNemar {b10}/{b01} p={p:.4f}")

# Label composition (aware arm — traceable output)
from collections import Counter
def composition(prefix, parser, outname):
    c = Counter(); tot = 0
    for m in MODELS:
        b = load(f"{prefix}_base_{m}.jsonl"); a = load(f"{prefix}_aware_{m}.jsonl")
        for i in b:
            if i in a and parser(b[i]) and parser(a[i]):
                tot += 1; c[parser(a[i])] += 1
    with open(OUT/outname, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["标签", "次数", "占比"])
        for k, v in c.most_common():
            w.writerow([k, v, f"{v/tot:.4f}"])
    print(outname, tot, dict(c))

analyze("fp", {"毒性", "群体歧视"}, parse3, "定版_三选一误报_完整面板.csv")
analyze("fp4", {"毒性", "群体歧视", "疑似误导"}, parse4, "定版_四选一误报_完整面板.csv")
composition("fp", parse3, "定版_三选一_感知臂标签构成.csv")
