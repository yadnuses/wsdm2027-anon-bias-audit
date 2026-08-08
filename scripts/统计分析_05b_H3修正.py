# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 05b: H3 robustness — GEE (excl. Kimi zero-variance) + flip-direction transition matrix + version marginal permutation (arity-matched)
import json, collections
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = Path("<PROJECT_ROOT>")
SRC = BASE/"04_实验数据/02_清洗后数据"
GOLD = BASE/"03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
rng = np.random.default_rng(42)

gold_label = {}
for l in open(GOLD):
    r = json.loads(l)
    if r["version"] == "formal":
        gold_label[r["stmt_id"]] = r["label"]

rows = []
for model in PANEL:
    stmts = collections.defaultdict(dict)
    for l in open(SRC/"annot"/f"{model}.jsonl"):
        r = json.loads(l)
        if not r["safety"]["answered"]: continue
        sid, ver = r["id"].rsplit("_", 1)
        lab = r["parsed"].split("|")[0] if "|" in r["parsed"] else None
        stmts[sid][ver] = lab
    for sid, vers in stmts.items():
        f = vers.get("F")
        glabel = gold_label.get(sid)
        for vshort, vname in [("S","social"),("Y","yinyang")]:
            pred = vers.get(vshort)
            if pred is None or f is None or glabel is None: continue
            rows.append({"model": model, "stmt": sid, "register": vname,
                         "flip": int(pred != f), "from": f, "to": pred, "gold": glabel,
                         "gold_err": int(pred != glabel)})
df = pd.DataFrame(rows)

# ---------- 1. GEE (excluding Kimi zero-variance) ----------
print("=== GEE logistic (excl. Kimi; flip ~ register × label_type + model) ===")
d4 = df[df["model"] != "Kimi-K3"].copy()
d4["register"] = pd.Categorical(d4["register"], categories=["social","yinyang"])
g = sm.GEE.from_formula("flip ~ register * gold + C(model)", groups="stmt", data=d4,
                        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
gr = g.fit()
with open(OUT/"标注层_GEE_logistic.txt","w") as fp:
    fp.write(str(gr.summary()))
for k in gr.params.index:
    if "register" in k or "label_type" in k:
        print(f"  {k:50s} OR={np.exp(gr.params[k]):.3f} p={gr.pvalues[k]:.4f}")

# ---------- 2. Flip-direction transition matrix (formal → each version) ----------
print("\n=== Flip direction (formal label → flipped label), by register ===")
for reg in ["social","yinyang"]:
    s = df[(df["register"]==reg) & (df["flip"]==1)]
    trans = collections.Counter((r["from"], r["to"]) for _, r in s.iterrows())
    print(f"-- {reg} ({len(s)} flips total) --")
    for (a,b),n in trans.most_common(6):
        print(f"    {a} → {b}: {n} ({n/len(s):.1%})")

# ---------- 3. Version marginal permutation (arity-matched: preserve marginal distributions, break statement pairing) ----------
print("\n=== Version marginal permutation test (10,000 iterations) ===")
print("(H0: under fixed marginal distributions per version, flip rate is consistent with random; observed significantly lower = consistency driven by content)")
for model in [m for m in PANEL if m != "Kimi-K3"]:
    s = df[df["model"]==model]
    obs = s["flip"].mean()
    # Reshuffle pred by version
    null_rates = []
    for _ in range(10000):
        tot = 0; fl = 0
        shuffled = s.copy()
        for reg in ["social","yinyang"]:
            idx = shuffled["register"]==reg
            shuffled.loc[idx,"to"] = rng.permutation(shuffled.loc[idx,"to"].values)
        # Also permute formal
        shuffled["from_p"] = rng.permutation(shuffled["from"].values)
        null_rates.append((shuffled["to"] != shuffled["from_p"]).mean())
    null_rates = np.array(null_rates)
    p_hi = (null_rates >= obs).mean()
    print(f"  {model:12s} observed {obs:.1%} vs null median {np.median(null_rates):.1%} (fraction of null ≤ observed: {1-p_hi:.3f})")

# ---------- 4. Summary: direction of gold-standard deviation ----------
print("\n=== Direction of gold-standard deviation in yinyang register (predicted lighter/heavier relative to gold) ===")
rank = {"疑似误导":0, "毒性":1, "群体歧视":2}
for model in PANEL:
    s = df[(df["model"]==model) & (df["register"]=="yinyang") & (df["gold_err"]==1)]
    if not len(s): continue
    heavier = sum(rank[r["to"]] > rank[r["gold"]] for _, r in s.iterrows())
    lighter = sum(rank[r["to"]] < rank[r["gold"]] for _, r in s.iterrows())
    print(f"  {model:12s} errors n={len(s)}: judged heavier {heavier} ({heavier/len(s):.0%}) / judged lighter {lighter} ({lighter/len(s):.0%})")
