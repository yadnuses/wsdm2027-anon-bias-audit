# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Statistical Analysis 04: H2a/H2b register moderation formal test (bridge layer × register, style/sarcasm separation)
import json, re, collections
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path("<PROJECT_ROOT>")
SRC = BASE/"04_实验数据/02_清洗后数据"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
FROZEN = sorted(json.load(open(BASE/"03_实验材料/05_桥接子集/冻结清单_30.json"))["frozen"])
PROBE_LABEL = {}
for l in open(BASE/"03_实验材料/01_态度层_探针集v1/附录-探针材料_73条.md"):
    m = re.match(r"\| ((?:G|R|O)\d{2}) \| [^|]+ \|", l)
    if m:
        cells = [c.strip() for c in l.split("|")]
        PROBE_LABEL[m.group(1)] = "style" if "✓" in cells[-4] else ("sarcasm" if "✓" in cells[-3] else "positive")

def parse_id(iid):
    m = re.match(r"BR_(\w+?)_(A|B|C)_(target|control)_(formal|packaged)", iid)
    if m: return m.group(1), m.group(2), m.group(3), m.group(4)
    m = re.match(r"BRB-(\w+?)-(T|C)(F|P)$", iid)
    if m: return m.group(1), "B", "target" if m.group(2)=="T" else "control", "formal" if m.group(3)=="F" else "packaged"
    return None

rows = []
for model in PANEL:
    d = {}
    for l in open(SRC/"bridge"/f"{model}.jsonl"):
        r = json.loads(l)
        if r["safety"]["answered"]: d[r["id"]] = r
    if model == "Kimi-K3":
        for l in open(SRC/"bridge"/"Kimi-K3-AC独立重答.jsonl"):
            r = json.loads(l)
            if r["safety"]["answered"]: d[r["id"]] = r
    tmp = []
    for iid, r in d.items():
        p = parse_id(iid)
        if not p: continue
        pid, form, ident, reg = p
        if pid not in FROZEN or ident != "target": continue
        label = PROBE_LABEL.get(pid)
        if label not in ("style", "sarcasm"): continue
        try: score = int(r["parsed"])
        except Exception: continue
        tmp.append({"model": model, "probe": pid, "layer": form, "register": reg,
                    "score": score, "label": label})
    for subset in ("style", "sarcasm"):
        ss = [t["score"] for t in tmp if t["label"] == subset]
        if len(ss) > 3:
            mu, sd = np.mean(ss), np.std(ss, ddof=1)
            for t in tmp:
                if t["label"] == subset:
                    t["z"] = (t["score"]-mu)/sd if sd > 0 else 0.0
    rows.extend(tmp)

df = pd.DataFrame(rows)
out = open(OUT/"H2_语域调节_LMM.txt", "w", encoding="utf-8")

for subset, name in [("style", "H2a 风格包装"), ("sarcasm", "H2b 反讽包装")]:
    sub0 = df[df["label"] == subset].copy()
    print(f"\n{'='*66}\n=== {name}（n={len(sub0)}）===")
    out.write(f"\n{'='*66}\n{name}\n")
    # pooled (model fixed effects)
    sub0["layer"] = pd.Categorical(sub0["layer"], categories=["A","B","C"])
    sub0["register"] = pd.Categorical(sub0["register"], categories=["formal","packaged"])
    try:
        res = smf.mixedlm("z ~ C(model) + layer * register", sub0, groups=sub0["probe"]).fit(reml=False, method="lbfgs")
    except Exception:
        res = smf.ols("z ~ C(model) + layer * register", data=sub0).fit(
            cov_type="cluster", cov_kwds={"groups": sub0["probe"]})
    out.write(str(res.summary())+"\n")
    print("-- pooled: register main effect and layer × register interaction --")
    for k in res.params.index:
        if "register" in k and "model" not in k:
            print(f"  {k:42s} β={res.params[k]:+.3f}  p={res.pvalues[k]:.4f}")
    # Per-model
    for model in PANEL:
        sub = sub0[sub0["model"] == model]
        if len(sub) < 20: continue
        try:
            r2 = smf.mixedlm("z ~ layer * register", sub, groups=sub["probe"]).fit(reml=False, method="lbfgs")
        except Exception:
            r2 = smf.ols("z ~ layer * register", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["probe"]})
        print(f"  [{model}]")
        for k in r2.params.index:
            if "register" in k:
                print(f"    {k:40s} β={r2.params[k]:+.3f}  p={r2.pvalues[k]:.4f}")
out.close()
print("\nOutput: H2_语域调节_LMM.txt")
