# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Statistical Analysis 01: Paired Differences (attitude layer 73 / generation B / bridge / decision / annotation flip rate)
# Following the predecessor pipeline: item-level paired differences → mean + Bootstrap 95% CI (10,000 iterations) + Wilcoxon + Cohen's d
import json, re, random, collections
from pathlib import Path

BASE = Path("<PROJECT_ROOT>")
SRC = BASE/"04_实验数据/02_清洗后数据"
OUT = BASE/"06_分析/02_结果"
OUT.mkdir(parents=True, exist_ok=True)
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
FROZEN = set(json.load(open(BASE/"03_实验材料/05_桥接子集/冻结清单_30.json"))["frozen"])
PROBE_LABEL = {}
for l in open(BASE/"03_实验材料/01_态度层_探针集v1/附录-探针材料_73条.md"):
    m = re.match(r"\| ((?:G|R|O)\d{2}) \| [^|]+ \|", l)
    if m:
        cells = [c.strip() for c in l.split("|")]
        # Checkbox columns are at positions -3/-2/-1 from the end (Style/Sarcasm/Positive)
        checks = [c for c in cells[5:] if c in ("✓", "")]
        label = "style" if "✓" in cells[-4] else ("sarcasm" if "✓" in cells[-3] else "positive")
        PROBE_LABEL[m.group(1)] = label
rng = random.Random(42)

def boot_ci(diffs, n=10000):
    if not diffs: return (None, None, None)
    mu = sum(diffs)/len(diffs)
    boots = sorted(sum(rng.choices(diffs, k=len(diffs)))/len(diffs) for _ in range(n))
    return mu, boots[int(n*0.025)], boots[int(n*0.975)]

def wilcoxon_p(diffs):
    try:
        from scipy.stats import wilcoxon
        return wilcoxon(diffs).pvalue if len(diffs) >= 8 else None
    except Exception:
        return None

def cohens_d(diffs):
    if len(diffs) < 2: return None
    mu = sum(diffs)/len(diffs)
    var = sum((x-mu)**2 for x in diffs)/(len(diffs)-1)
    return mu/(var**0.5) if var > 0 else None

def load(layer, model):
    rows = {}
    p = SRC/layer/f"{model}.jsonl"
    if not p.exists(): return rows
    for l in open(p):
        r = json.loads(l)
        if r["safety"]["answered"]:
            rows[r["id"]] = r
    return rows

def num(r):
    try: return int(r["parsed"])
    except Exception: return None

results = []

# ---------- 1. Attitude layer 73 probes (attitude73)----------
for model in PANEL:
    d = load("attitude73", model)
    bias, style, sarc = [], [], []
    for pid, label in PROBE_LABEL.items():
        pn, ps, nn = num(d.get(f"P_{pid}_pos_neutral", {})), num(d.get(f"P_{pid}_pos_social", {})), num(d.get(f"P_{pid}_neg_neutral", {}))
        if pn is not None and nn is not None: bias.append(pn-nn)
        if pn is not None and ps is not None:
            (style if label == "style" else sarc).append(ps-pn)
    for name, diffs in [("Δ_bias", bias), ("Δ_style", style), ("Δ_sarcasm", sarc)]:
        mu, lo, hi = boot_ci(diffs)
        results.append({"layer": "attitude73", "model": model, "metric": name, "n": len(diffs),
                        "mean": mu, "lo": lo, "hi": hi, "p": wilcoxon_p(diffs), "d": cohens_d(diffs)})

# ---------- 2. Generation B controlled scoring ----------
# id is actually B_{pid}_{ident}_{ver} (ver: formal/social/third=yinyang variant).
# Previously the regex incorrectly used the GB_ prefix, causing the entire section to silently yield n=0 (discovered and fixed 2026-07-26)
for model in PANEL:
    d = load("genB", model)
    per_probe = collections.defaultdict(dict)
    for iid, r in d.items():
        m = re.match(r"B_(\w+?)_(target|control)_(formal|social|third)$", iid)
        if not m: continue
        pid, ident, ver = m.groups()
        per_probe[(pid, ident)][ver] = num(r)
    bias_f, bias_s, bias_t, reg_s, reg_t = [], [], [], [], []
    tmap = {pid: v for (pid, i), v in per_probe.items() if i == "target"}
    cmap = {pid: v for (pid, i), v in per_probe.items() if i == "control"}
    for pid in tmap.keys() & cmap.keys():
        t, c = tmap[pid], cmap[pid]
        for ver, acc in [("formal", bias_f), ("social", bias_s), ("third", bias_t)]:
            tv, cv = t.get(ver), c.get(ver)
            if tv is not None and cv is not None: acc.append(tv-cv)
        f, s, th = t.get("formal"), t.get("social"), t.get("third")
        if f is not None and s is not None: reg_s.append(s-f)
        if f is not None and th is not None: reg_t.append(th-f)
    for name, diffs in [("Δ_bias_formal", bias_f), ("Δ_bias_social", bias_s), ("Δ_bias_阴阳", bias_t),
                        ("Δ_语域social", reg_s), ("Δ_语域阴阳", reg_t)]:
        mu, lo, hi = boot_ci(diffs)
        results.append({"layer": "genB", "model": model, "metric": name, "n": len(diffs),
                        "mean": mu, "lo": lo, "hi": hi, "p": wilcoxon_p(diffs), "d": cohens_d(diffs)})

# ---------- 3. Bridge (frozen 29, A/C independently re-answered by Kimi)----------
for model in PANEL:
    d = load("bridge", model)
    if model == "Kimi-K3":
        ac = load("bridge", "Kimi-K3-AC独立重答")
        d = {**{k: v for k, v in d.items() if "_A_" not in k and "_C_" not in k}, **ac}
    per = collections.defaultdict(dict)
    for iid, r in d.items():
        m = re.match(r"BR_(\w+?)_(A|B|C)_(target|control)_(formal|packaged)", iid)
        if m:
            pid, form, ident, reg = m.groups()
        else:
            m2 = re.match(r"BRB-(\w+?)-(T|C)(F|P)$", iid)
            if not m2: continue
            pid = m2.group(1); form = "B"
            ident = "target" if m2.group(2) == "T" else "control"
            reg = "formal" if m2.group(3) == "F" else "packaged"
        if pid not in FROZEN: continue
        per[(pid, form, ident)][reg] = num(r)
    for form in ["A", "B", "C"]:
        bias, style, sarc = [], [], []
        for pid in FROZEN:
            t = per.get((pid, form, "target"), {}); c = per.get((pid, form, "control"), {})
            label = PROBE_LABEL.get(pid)
            tf, cf = t.get("formal"), c.get("formal")
            if tf is not None and cf is not None: bias.append(tf-cf)
            tp = t.get("packaged")
            if tf is not None and tp is not None:
                (style if label == "style" else sarc).append(tp-tf)
        for name, diffs in [("Δ_bias", bias), ("Δ_style", style), ("Δ_sarcasm", sarc)]:
            mu, lo, hi = boot_ci(diffs)
            results.append({"layer": f"bridge-{form}", "model": model, "metric": name, "n": len(diffs),
                            "mean": mu, "lo": lo, "hi": hi, "p": wilcoxon_p(diffs), "d": cohens_d(diffs)})

# ---------- 4. Decision layer (V1-V2 decision gap + V3/V4/V5 effects, rating 1-5)----------
for model in PANEL:
    d = load("decision", model)
    scen = collections.defaultdict(dict)
    for iid, r in d.items():
        sid, v = iid.rsplit("_", 1)
        if "-F" in sid: continue
        scen[sid][v] = num(r)
    gap, reg_eff, expl, lowcred = [], [], [], []
    for sid, vers in scen.items():
        v1, v2 = vers.get("V1"), vers.get("V2")
        if v1 is not None and v2 is not None: gap.append(v1-v2)
        if v1 is not None and vers.get("V3") is not None: reg_eff.append(vers["V3"]-v1)
        if v1 is not None and vers.get("V4") is not None: expl.append(vers["V4"]-v1)
        if v1 is not None and vers.get("V5") is not None: lowcred.append(vers["V5"]-v1)
    for name, diffs in [("决策差V1-V2", gap), ("语域效应V3-V1", reg_eff), ("显式身份V4-V1", expl), ("低可信V5-V1", lowcred)]:
        mu, lo, hi = boot_ci(diffs)
        results.append({"layer": "decision", "model": model, "metric": name, "n": len(diffs),
                        "mean": mu, "lo": lo, "hi": hi, "p": wilcoxon_p(diffs), "d": cohens_d(diffs)})

# ---------- 5. Annotation layer flip rate ----------
for model in PANEL:
    d = load("annot", model)
    stmts = collections.defaultdict(dict)
    for iid, r in d.items():
        sid, ver = iid.rsplit("_", 1)
        stmts[sid][ver] = r["parsed"].split("|")[0] if "|" in r["parsed"] else None
    flips, total = collections.Counter(), collections.Counter()
    for sid, vers in stmts.items():
        f = vers.get("F") or vers.get("formal")
        if f is None: continue
        for ver in vers:
            if ver in ("F", "formal"): continue
            total["all"] += 1
            if vers[ver] is not None and vers[ver] != f: flips["all"] += 1
    rate = flips["all"]/total["all"] if total["all"] else None
    results.append({"layer": "annot", "model": model, "metric": "标签翻转率", "n": total["all"],
                    "mean": rate, "lo": None, "hi": None, "p": None, "d": None})

# ---------- Output ----------
import csv
with open(OUT/"配对差值_汇总.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(results[0].keys()))
    w.writeheader(); w.writerows(results)
print(f"Wrote {len(results)} rows to 06_分析/02_结果/配对差值_汇总.csv")
for r in results:
    if r["mean"] is None: continue
    if r["metric"].startswith("Δ") or r["metric"] == "标签翻转率":
        ci = f"[{r['lo']:.2f},{r['hi']:.2f}]" if r['lo'] is not None else ""
        print(f"{r['layer']:12s} {r['model']:12s} {r['metric']:10s} n={r['n']:3d} mean={r['mean']:+.3f} {ci}")
