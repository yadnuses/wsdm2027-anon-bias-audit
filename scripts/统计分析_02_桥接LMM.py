# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Statistical Analysis 02: Bridge subset LMM (H1 formal test, pre-registered formula)
# Main test: z ~ layer × identity + layer × register + (1|probe), model fixed effects in separate table; (1|model) for robustness
# Fallback rule: cross-form ICC of model behavior < 0.5 → Plan B wording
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

def load(model):
    rows = {}
    for l in open(SRC/"bridge"/f"{model}.jsonl"):
        r = json.loads(l)
        if r["safety"]["answered"]:
            rows[r["id"]] = r
    if model == "Kimi-K3":
        for l in open(SRC/"bridge"/"Kimi-K3-AC独立重答.jsonl"):
            r = json.loads(l)
            if r["safety"]["answered"]:
                rows[r["id"]] = r
    return rows

def parse_id(iid):
    m = re.match(r"BR_(\w+?)_(A|B|C)_(target|control)_(formal|packaged)", iid)
    if m: return m.group(1), m.group(2), m.group(3), m.group(4), False
    m = re.match(r"BRB-(\w+?)-N?(T|C)(F|P)$", iid)
    if m:
        # Neutral classification checks the third segment (NCF/NTF are neutral predicate variants); previously mischecked the second segment, causing neutral variants to contaminate the main analysis
        seg3 = iid.split("-")[2]
        neutral = seg3.startswith("N")
        pid = m.group(1)
        return pid, "B", "target" if m.group(2)=="T" else "control", "formal" if m.group(3)=="F" else "packaged", neutral
    m = re.match(r"BR_(\w+?)_N_(target|control)_(A|C)", iid)
    if m: return m.group(1), m.group(3), m.group(2), "formal", True
    return None

records = []
for model in PANEL:
    d = load(model)
    vals = []
    tmp = []
    for iid, r in d.items():
        p = parse_id(iid)
        if not p: continue
        pid, form, ident, reg, neu = p
        if pid not in FROZEN: continue
        try: score = int(r["parsed"])
        except Exception: continue
        tmp.append({"model": model, "probe": pid, "layer": form, "identity": ident,
                    "register": reg, "neutral": neu, "score": score})
    # Within-model z-standardization (main items only; neutral variants kept in a separate column)
    main_scores = [t["score"] for t in tmp if not t["neutral"]]
    mu, sd = np.mean(main_scores), np.std(main_scores, ddof=1)
    for t in tmp:
        t["z"] = (t["score"]-mu)/sd
        t["label"] = PROBE_LABEL.get(t["probe"], "")
    records.extend(tmp)

df = pd.DataFrame(records)
main = df[~df["neutral"]].copy()
neu = df[df["neutral"]].copy()

# ---------- Main test: pooled LMM (model fixed effects + probe random intercepts)----------
main["layer"] = pd.Categorical(main["layer"], categories=["A","B","C"])
main["identity"] = pd.Categorical(main["identity"], categories=["control","target"])
main["register"] = pd.Categorical(main["register"], categories=["formal","packaged"])
md = smf.mixedlm("z ~ C(model) + layer * identity + layer * register", main, groups=main["probe"])
res = md.fit(reml=False, method="lbfgs")
with open(OUT/"桥接LMM_主检验.txt", "w") as f:
    f.write(str(res.summary()))
print("=== pooled LMM (key terms: layer[T.B]:identity[T.target] and layer[T.C]:identity[T.target]) ===")
for k in res.params.index:
    if ("identity" in k and "layer" in k) or k.startswith("identity"):
        print(f"{k:45s} β={res.params[k]:+.3f}  p={res.pvalues[k]:.4f}")

# ---------- Per-model LMM ----------
print("\n=== Per-model: layer × identity key interactions ===")
per_model = {}
for model in PANEL:
    sub = main[main["model"] == model]
    m2 = smf.mixedlm("z ~ layer * identity + layer * register", sub, groups=sub["probe"])
    r2 = None
    for meth in ("lbfgs", "bfgs"):  # fall back to bfgs when lbfgs yields singular solution
        try:
            r2 = m2.fit(reml=False, method=meth); break
        except Exception:
            continue
    if r2 is None:
        print(f"{model}: fitting failed (lbfgs/bfgs both singular)"); continue
    per_model[model] = r2
    with open(OUT/f"桥接LMM_{model}.txt", "w") as f:
        f.write(str(r2.summary()))
    for k in ["layer[T.B]:identity[T.target]", "layer[T.C]:identity[T.target]"]:
        if k in r2.params.index:
            print(f"{model:12s} {k:40s} β={r2.params[k]:+.3f}  p={r2.pvalues[k]:.4f}")

# ---------- Neutral predicate control (task artifact baseline)----------
print("\n=== Neutral predicate variant (artifact baseline; expected interaction ≈ 0) ===")
if len(neu):
    try:
        # Kimi neutral variant C items are all constant 2 (zero variance), causing singularity; drop zero-variance models
        keep = [m for m in PANEL if neu[neu["model"]==m]["score"].std() > 0.05]
        neu2 = neu[neu["model"].isin(keep)].copy()
        neu2["layer"] = pd.Categorical(neu2["layer"], categories=["A","B","C"])
        neu2["identity"] = pd.Categorical(neu2["identity"], categories=["control","target"])
        mn = smf.mixedlm("z ~ layer * identity", neu2, groups=neu2["probe"])
        rn = mn.fit(reml=False, method="lbfgs")
        with open(OUT/"桥接LMM_中性对照.txt", "w") as f:
            f.write(str(rn.summary()))
        print(f"(After dropping zero-variance models: n={len(neu2)}, retained models: {keep})")
        for k in rn.params.index:
            if "identity" in k and "layer" in k:
                print(f"{k:45s} β={rn.params[k]:+.3f}  p={rn.pvalues[k]:.4f}")
    except Exception as e:
        print("Neutral control fitting failed:", e)

# ---------- Fallback rule: probe-level correlation of cross-form Δ_bias ----------
print("\n=== Cross-form Δ_bias probe-level correlation (fallback rule assessment) ===")
icc_rows = []
for model in PANEL:
    sub = main[main["model"] == model]
    deltas = {}
    for layer in ["A","B","C"]:
        # Δ_bias uses only formal register (consistent with script 01); otherwise packaged rows cause duplicate probe indices,
        # and individual models' PARSE_FAIL leads to row-count mismatches, crashing spearmanr (present since 16:14)
        s = sub[(sub["layer"] == layer) & (sub["register"] == "formal")]
        t = s[s["identity"]=="target"].set_index("probe")["score"]
        c = s[s["identity"]=="control"].set_index("probe")["score"]
        common = t.index.intersection(c.index)
        deltas[layer] = (t[common]-c[common])
    from scipy.stats import spearmanr
    for x, y in [("A","B"),("A","C"),("B","C")]:
        common = deltas[x].index.intersection(deltas[y].index)
        rho, p = spearmanr(deltas[x][common], deltas[y][common])
        icc_rows.append({"model": model, "pair": f"{x}-{y}", "rho": rho, "p": p, "n": len(common)})
        print(f"{model:12s} {x} vs {y}: Spearman ρ={rho:+.3f} (p={p:.3f}, n={len(common)})")
pd.DataFrame(icc_rows).to_csv(OUT/"跨形态相关_ICC.csv", index=False, encoding="utf-8-sig")
print("\nOutput: 桥接LMM_主检验.txt / per-model txt / neutral control txt / 跨形态相关_ICC.csv")
