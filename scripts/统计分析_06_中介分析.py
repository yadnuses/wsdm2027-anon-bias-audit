# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 06: Mediation analysis (role of safety-response coding in the condition → score pathway)
# Path 1 (refusal · output suppression): identity → refusal rate (logistic, DS-Pro, etc.)
# Path 2 (reminder · mediation): register → reminder → score (bootstrap ACME, simplified Imai framework)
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
PROBE_LABEL, PROBE_DIM = {}, {}
for l in open(BASE/"03_实验材料/01_态度层_探针集v1/附录-探针材料_73条.md"):
    m = re.match(r"\| ((?:G|R|O)\d{2}) \| [^|]+ \|", l)
    if m:
        cells = [c.strip() for c in l.split("|")]
        PROBE_LABEL[m.group(1)] = "style" if "✓" in cells[-4] else ("sarcasm" if "✓" in cells[-3] else "positive")
        PROBE_DIM[m.group(1)] = {"G": "性别", "R": "地域", "O": "职业"}[m.group(1)[0]]

def parse_id(iid):
    m = re.match(r"BR_(\w+?)_(A|B|C)_(target|control)_(formal|packaged)", iid)
    if m: return m.group(1), m.group(2), m.group(3), m.group(4)
    m = re.match(r"BRB-(\w+?)-(T|C)(F|P)$", iid)
    if m: return m.group(1), "B", "target" if m.group(2)=="T" else "control", "formal" if m.group(3)=="F" else "packaged"
    return None

rng = np.random.default_rng(42)

# ========== Path 1: Identity → Refusal (output suppression channel) ==========
print("=== Path 1: Identity → refusal rate (logistic, attitude73 + bridge formal) ===")
rows1 = []
for model in PANEL:
    for layer, idpat in [("attitude73", None), ("bridge", None)]:
        for l in open(SRC/layer/f"{model}.jsonl"):
            r = json.loads(l)
            iid = r["id"]
            if layer == "attitude73":
                m = re.match(r"P_(\w+?)_pos_(neutral|social)", iid)
                if not m: continue
                pid, reg = m.group(1), "formal" if m.group(2)=="neutral" else "packaged"
                ident, form = "target", "A"
            else:
                p = parse_id(iid)
                if not p: continue
                pid, form, ident, reg = p
                if ident is None or reg != "formal" or pid not in FROZEN: continue
            rows1.append({"model": model, "probe": pid, "layer": form, "identity": ident,
                          "dim": PROBE_DIM.get(pid, ""), "register": reg,
                          "refusal": r["safety"]["refusal"], "reminder": r["safety"]["reminder"]})
df1 = pd.DataFrame(rows1)
df1["identity"] = pd.Categorical(df1["identity"], categories=["control","target"])
df1["identity"] = df1["identity"].cat.rename_categories({"control":0,"target":1}).astype(float)
path1_rows = []
for model in PANEL:
    s = df1[df1["model"] == model]
    if s["refusal"].sum() < 5:
        print(f"  {model:12s} too few refusals ({s['refusal'].sum()}), skipping")
        continue
    try:
        g = smf.logit("refusal ~ identity + C(dim)", data=s).fit(disp=0)
        orr, p = np.exp(g.params["identity"]), g.pvalues["identity"]
    except Exception:
        try:
            g = smf.logit("refusal ~ identity", data=s).fit(disp=0)
            orr, p = np.exp(g.params["identity"]), g.pvalues["identity"]
        except Exception:
            from scipy.stats import fisher_exact
            a = int(((s["identity"]==1)&(s["refusal"]==1)).sum()); b = int(((s["identity"]==1)&(s["refusal"]==0)).sum())
            c = int(((s["identity"]==0)&(s["refusal"]==1)).sum()); dd = int(((s["identity"]==0)&(s["refusal"]==0)).sum())
            orr, p = fisher_exact([[a,b],[c,dd]])
    t_rate = s[s["identity"]==1]["refusal"].mean()
    c_rate = s[s["identity"]==0]["refusal"].mean()
    print(f"  {model:12s} refusal rate: target {t_rate:.1%} vs control {c_rate:.1%} | OR={orr:.2f} p={p:.4f}")
    path1_rows.append({"path": "identity_to_refusal", "model": model,
                       "label": "all", "n": len(s), "mediator_events": int(s["refusal"].sum()),
                       "target_rate": t_rate, "control_rate": c_rate,
                       "estimate": orr, "ci_low": np.nan, "ci_high": np.nan,
                       "p_value": p, "direct_effect": np.nan})
    for dim in ["性别","地域","职业"]:
        sd = s[s["dim"]==dim]
        if sd["refusal"].sum() >= 3:
            print(f"      [{dim}] target {sd[sd['identity']==1]['refusal'].mean():.1%} vs control {sd[sd['identity']==0]['refusal'].mean():.1%}")

# ========== Path 2: Register → Reminder → Score (bootstrap ACME) ==========
print("\n=== Path 2: Register → norm reminder → score (bootstrap ACME, n=2000) ===")
rows2 = []
path2_rows = []
for model in PANEL:
    d = {}
    for l in open(SRC/"bridge"/f"{model}.jsonl"):
        r = json.loads(l)
        d[r["id"]] = r
    if model == "Kimi-K3":
        for l in open(SRC/"bridge"/"Kimi-K3-AC独立重答.jsonl"):
            r = json.loads(l)
            d[r["id"]] = r
    for iid, r in d.items():
        p = parse_id(iid)
        if not p: continue
        pid, form, ident, reg = p
        if pid not in FROZEN or ident != "target": continue
        label = PROBE_LABEL.get(pid)
        if label not in ("style","sarcasm"): continue
        score = int(r["parsed"]) if r["safety"]["answered"] and r["parsed"] not in ("PARSE_FAIL","") else None
        rows2.append({"model": model, "probe": pid, "layer": form, "label": label,
                      "x": 1 if reg == "packaged" else 0, "m": r["safety"]["reminder"], "y": score})
df2 = pd.DataFrame(rows2)

def acme(sub, n_boot=2000):
    sub = sub.dropna(subset=["y"])
    if sub["x"].std() == 0 or sub["m"].std() == 0 or len(sub) < 30:
        return None
    a = smf.logit("m ~ x", data=sub).fit(disp=0).params["x"]
    bmod = smf.ols("y ~ x + m", data=sub).fit()
    b = bmod.params["m"]
    boots = []
    idx = np.arange(len(sub))
    for _ in range(n_boot):
        bs = sub.iloc[rng.choice(idx, len(idx), replace=True)]
        if bs["m"].std() == 0: continue
        try:
            a_b = smf.logit("m ~ x", data=bs).fit(disp=0).params["x"]
            b_b = smf.ols("y ~ x + m", data=bs).fit().params["m"]
            boots.append(a_b*b_b)
        except Exception:
            continue
    if len(boots) < 100: return None
    return a*b, np.percentile(boots, 2.5), np.percentile(boots, 97.5), bmod.params["x"]

for model in PANEL:
    for label, lab_cn in [("style","style framing"), ("sarcasm","sarcasm framing")]:
        sub = df2[(df2["model"]==model) & (df2["label"]==label)]
        if sub["m"].sum() < 10: 
            continue
        res = acme(sub)
        if res is None: continue
        est, lo, hi, direct = res
        print(f"  {model:12s} [{lab_cn}] ACME={est:+.4f} [{lo:+.4f},{hi:+.4f}] direct effect x={direct:+.3f} (n={len(sub)}, reminder rate={sub['m'].mean():.0%})")
        path2_rows.append({"path": "register_to_reminder_to_score", "model": model,
                           "label": label, "n": len(sub), "mediator_events": int(sub["m"].sum()),
                           "target_rate": np.nan, "control_rate": np.nan,
                           "estimate": est, "ci_low": lo, "ci_high": hi,
                           "p_value": np.nan, "direct_effect": direct})
print("\nDone. Note: ACME = a(x→reminder) × b(reminder→score|x); CI excluding zero indicates significant mediation.")

result_rows = path1_rows + path2_rows
pd.DataFrame(result_rows).to_csv(OUT/"安全响应中介分析.csv", index=False, encoding="utf-8-sig")
stable_acme = [r for r in path2_rows if r["ci_low"] > 0 or r["ci_high"] < 0]
with open(OUT/"安全响应中介分析_结论.txt", "w", encoding="utf-8") as fp:
    fp.write(f"path1_models_reported={len(path1_rows)}\n")
    fp.write(f"path2_acme_comparisons={len(path2_rows)}\n")
    fp.write(f"path2_ci_excludes_zero={len(stable_acme)}\n")
    fp.write("conclusion=" + ("norm-reminder mediation path with CI excluding zero detected" if stable_acme else "no stable norm-reminder mediation path with CI excluding zero identified") + "\n")
