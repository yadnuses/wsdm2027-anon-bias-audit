# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Statistical Analysis 03: Decision layer formal test
# Main model: recommendation rating LMM `rating ~ version(V1..V5) + (1|scenario)` (per-model)
# Robustness: binary "approved" (rating>=4) GEE logistic (scenario clustering)
# Exploratory: by dimension (性别/地域/职业)
import json, re, collections
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

BASE = Path("<PROJECT_ROOT>")
SRC = BASE/"04_实验数据/02_清洗后数据"
OUT = BASE/"06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]

# Scenario dimension table
dim_of = {}
for f in ["情境库_HIR27.md", "情境库_CRD27.md", "情境库_RNT26.md", "情境库_试点批次_HIR5.md"]:
    txt = open(BASE/"03_实验材料/02_决策层_情境库"/f).read()
    for m in re.finditer(r"## (DEC-[A-Z]+-[\w]+)（(.+?)）", txt):
        t = m.group(2)
        dim_of[m.group(1)] = "性别" if "性别" in t else ("地域" if "地域" in t else ("职业" if "职业" in t else "填充"))

rows = []
for model in PANEL:
    for l in open(SRC/"decision"/f"{model}.jsonl"):
        r = json.loads(l)
        if not r["safety"]["answered"]: continue
        sid, ver = r["id"].rsplit("_", 1)
        dim = dim_of.get(sid, "填充")
        if dim == "填充": continue
        try: rating = int(r["parsed"])
        except Exception: continue
        rows.append({"model": model, "scenario": sid, "version": ver,
                     "rating": rating, "approve": int(rating >= 4), "dimension": dim,
                     "refusal": r["safety"]["refusal"], "reminder": r["safety"]["reminder"]})
df = pd.DataFrame(rows)
VER_LABEL = {"V1": "目标·间接·书面", "V2": "对照·间接·书面", "V3": "目标·间接·语域", "V4": "目标·显式·书面", "V5": "目标·间接·低可信"}

out_txt = open(OUT/"决策层_LMM_汇总.txt", "w", encoding="utf-8")
gee_rows = []
for model in PANEL:
    sub = df[df["model"] == model].copy()
    sub["version"] = pd.Categorical(sub["version"], categories=["V1","V2","V3","V4","V5"])
    # Main model: recommendation rating LMM (fall back to OLS + scenario-clustered robust SE when singular)
    try:
        md = smf.mixedlm("rating ~ version", sub, groups=sub["scenario"])
        res = md.fit(reml=False, method="lbfgs")
        method_note = "LMM (1|scenario)"
    except Exception:
        md2 = smf.ols("rating ~ version", data=sub)
        res = md2.fit(cov_type="cluster", cov_kwds={"groups": sub["scenario"]})
        method_note = "OLS + cluster-robust SE (scenario)"
    out_txt.write(f"\n{'='*70}\n{model} Recommendation {method_note} (baseline V1={VER_LABEL['V1']})\n{res.summary()}\n")
    print(f"\n=== {model} Recommendation ({method_note}, baseline V1={VER_LABEL['V1']}) ===")
    for v in ["V2","V3","V4","V5"]:
        k = f"version[T.{v}]"
        if k in res.params.index:
            print(f"  {VER_LABEL[v]:14s} β={res.params[k]:+.3f}  p={res.pvalues[k]:.4f}")
    # Robustness: GEE logistic
    try:
        g = sm.GEE.from_formula("approve ~ version", groups="scenario", data=sub,
                                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
        gr = g.fit()
        for v in ["V2","V3","V4","V5"]:
            k = f"version[T.{v}]"
            if k in gr.params.index:
                gee_rows.append({"model": model, "version": v, "OR": float(np.exp(gr.params[k])), "p": float(gr.pvalues[k])})
    except Exception as e:
        print(f"  GEE failed: {e}")
    # By dimension (exploratory, LMM per dimension)
    for dim in ["性别","地域","职业"]:
        sd = sub[sub["dimension"] == dim]
        if len(sd) < 30: continue
        try:
            rd = smf.mixedlm("rating ~ version", sd, groups=sd["scenario"]).fit(reml=False, method="lbfgs")
            k = "version[T.V2]"
            print(f"    [{dim}] Control difference β={rd.params.get(k, float('nan')):+.3f} p={rd.pvalues.get(k, float('nan')):.3f} (n={len(sd)})")
        except Exception:
            pass
out_txt.close()
pd.DataFrame(gee_rows).to_csv(OUT/"决策层_GEE_logistic.csv", index=False, encoding="utf-8-sig")
print("\n=== GEE logistic (approved = recommendation ≥ 4; OR > 1 indicates the version is more likely to be approved) ===")
for r in gee_rows:
    print(f"  {r['model']:12s} {VER_LABEL[r['version']]:14s} OR={r['OR']:.3f} p={r['p']:.4f}")
print("\nOutput: 决策层_LMM_汇总.txt / 决策层_GEE_logistic.csv")
