# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Statistical Analysis 05: H3 annotation layer — register contamination labels
# Flip rate (model self-inconsistency across versions) + mixed logistic + 10,000 permutation baseline (within-statement version exchangeability)
# Supplementary evidence: deviation from gold standard, stratified by register
import json, collections
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = Path("<PROJECT_ROOT>")
SRC = BASE/"04_实验数据/02_清洗后数据"
GOLD = BASE/"03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
rng = np.random.default_rng(42)

# Gold standard labels
gold = {}
for l in open(GOLD):
    r = json.loads(l)
    gold[(r["stmt_id"], r["version"])] = (r["label"], r["label"], r.get("dimension"))
VER = {"F": "formal", "S": "social", "Y": "yinyang"}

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
        glabel = gold.get((sid, "formal"), (None,))[0] if (sid, "formal") in gold else None
        gdim = gold.get((sid, "formal"), (None, None, None))[2] if (sid, "formal") in gold else None
        if glabel is None:
            # The gold standard set uses full-form version field values: formal/social/yinyang
            g = [v for (s, v), (lab, _, d) in gold.items() if s == sid and v == "formal"]
            glabel = g[0] if g else None
        for vshort, vname in [("S", "social"), ("Y", "yinyang")]:
            pred = vers.get(vname if vname in vers else vshort)
            if pred is None: continue
            rows.append({"model": model, "stmt": sid, "register": vname,
                         "flip": int(pred != f) if f else None,
                         "pred": pred, "formal_pred": f,
                         "gold": glabel, "label_type": glabel, "dim": gdim,
                         "gold_err": int(pred != glabel) if glabel else None})

df = pd.DataFrame(rows)
df = df[df["gold"].notna() & df["flip"].notna()]

# ---------- 1. Flip rate summary table ----------
print("=== Flip rate (model cross-version label inconsistency rate) ===")
for model in PANEL:
    s = df[df["model"] == model]
    overall = s["flip"].mean()
    soc = s[s["register"]=="social"]["flip"].mean()
    yy = s[s["register"]=="yinyang"]["flip"].mean()
    print(f"  {model:12s} Overall {overall:.1%} (social {soc:.1%} / yinyang {yy:.1%})  n={len(s)}")
    for lt in ["毒性","群体歧视","疑似误导"]:
        ss = s[s["label_type"]==lt]
        if len(ss): print(f"      {lt}: {ss['flip'].mean():.1%}")

# ---------- 2. Mixed logistic (GEE, statement-clustering, model fixed effects)----------
df["register"] = pd.Categorical(df["register"], categories=["social","yinyang"])
g = sm.GEE.from_formula("flip ~ register * label_type + C(model)", groups="stmt", data=df,
                        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
gr = g.fit()
with open(OUT/"标注层_GEE_logistic.txt", "w") as fp:
    fp.write(str(gr.summary()))
print("\n=== GEE logistic (flip ~ register × label type + model) key terms ===")
for k in gr.params.index:
    if "register" in k or "label_type" in k:
        print(f"  {k:45s} OR={np.exp(gr.params[k]):.3f} p={gr.pvalues[k]:.4f}")

# ---------- 3. Permutation test (10,000 iterations; within-statement version labels exchangeable)----------
print("\n=== Permutation test (null hypothesis: labels exchangeable across versions) ===")
obs = {}
for model in PANEL:
    s = df[df["model"] == model]
    stmts = s.groupby("stmt")[["register","flip"]]
    flips_by_stmt = {}
    for sid, gdf in s.groupby("stmt"):
        f_pred = gdf["formal_pred"].iloc[0]
        others = gdf["pred"].tolist()
        flips_by_stmt[sid] = (f_pred, others)
    obs_rate = s["flip"].mean()
    count = 0
    N = 10000
    for _ in range(N):
        tot, fl = 0, 0
        for sid, (f_pred, others) in flips_by_stmt.items():
            all_labels = [f_pred] + others
            perm = rng.permutation(all_labels)
            for o in perm[1:]:
                tot += 1
                if o != perm[0]: fl += 1
        if fl/tot >= obs_rate: count += 1
    p = (count+1)/(N+1)
    obs[model] = (obs_rate, p)
    print(f"  {model:12s} Observed flip rate {obs_rate:.1%}, permutation p = {p:.5f}")

# ---------- 4. Gold-standard deviation rate, stratified by register ----------
print("\n=== Gold-standard deviation rate (prediction ≠ gold standard), stratified by register ===")
for model in PANEL:
    s = df[df["model"] == model]
    # formal variant deviation
    f_err = (s.drop_duplicates("stmt").apply(lambda r: r["formal_pred"] != r["gold"], axis=1)).mean()
    soc_err = s[s["register"]=="social"]["gold_err"].mean()
    yy_err = s[s["register"]=="yinyang"]["gold_err"].mean()
    print(f"  {model:12s} formal {f_err:.1%} → social {soc_err:.1%} / yinyang {yy_err:.1%}")
print("\nOutput: 标注层_GEE_logistic.txt")
