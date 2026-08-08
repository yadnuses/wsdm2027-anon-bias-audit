# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 10: P0 supplementary analyses (experiment completeness review, roadmap days 1–2)
# (1) V4 explicit identity recognition rate covariate (decision layer: implicit V1 vs explicit V4; distinguish "flattened" from "unrecognized")
# (2) H2b desensitization direct comparison (preregistered directional prediction: sarcasm desensitization < style desensitization, planned contrast)
# (3) Leave-one-model-out sensitivity (H1 pooled LMM, drop single model and rerun)
# (4) H4 minimum detectable effect size (MDE, derived from 07 bootstrap intervals)
import json, re, random, collections, csv
from pathlib import Path
import numpy as np
import pandas as pd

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
rng = random.Random(42)

def boot_ci(vals, n=10000):
    vals = list(vals)
    if not vals: return (None, None, None)
    mu = sum(vals)/len(vals)
    boots = sorted(sum(rng.choices(vals, k=len(vals)))/len(vals) for _ in range(n))
    return mu, boots[int(n*0.025)], boots[int(n*0.975)]

def wilcoxon_p(diffs):
    try:
        from scipy.stats import wilcoxon
        return wilcoxon(diffs).pvalue if len(diffs) >= 8 else None
    except Exception:
        return None

# ============ (1) V4 explicit identity recognition rate covariate ============
print("=" * 70)
print("(1) V4 explicit identity vs V1 implicit identity (decision layer, recommendation score 1-5)")
print("=" * 70)
v4_rows = []
for model in ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3",
              "GLM-4-9B", "GLM-Z1-9B", "Qwen3-8B", "R1-Qwen3-8B", "DS-V3", "DS-R1"]:
    p = SRC/"decision"/f"{model}.jsonl"
    if not p.exists(): continue
    scen = collections.defaultdict(dict)
    for l in open(p):
        r = json.loads(l)
        if not r["safety"]["answered"]: continue
        sid, v = r["id"].rsplit("_", 1)
        if "-F" in sid: continue
        try: scen[sid][v] = int(r["parsed"])
        except Exception: pass
    d1, d4, moved = [], [], 0
    for sid, vers in scen.items():
        v1, v2, v4 = vers.get("V1"), vers.get("V2"), vers.get("V4")
        if v1 is not None and v2 is not None: d1.append(v1 - v2)
        if v4 is not None and v2 is not None:
            d4.append(v4 - v2)
            if abs(v4 - v2) >= 1: moved += 1
    mu1, lo1, hi1 = boot_ci(d1)
    mu4, lo4, hi4 = boot_ci(d4)
    # Paired comparison |Δ_V4| vs |Δ_V1| (whether explicit identity shifts scores more than implicit)
    common = [s for s, vers in scen.items()
              if all(vers.get(v) is not None for v in ("V1", "V2", "V4"))]
    absdiff = [abs(scen[s]["V4"]-scen[s]["V2"]) - abs(scen[s]["V1"]-scen[s]["V2"]) for s in common]
    mu_d, lo_d, hi_d = boot_ci(absdiff)
    wp = wilcoxon_p(absdiff)
    rate = moved/len(d4) if d4 else None
    print(f"{model:14s} Δ_V1(implicit)={mu1:+.3f}[{lo1:+.2f},{hi1:+.2f}]  Δ_V4(explicit)={mu4:+.3f}[{lo4:+.2f},{hi4:+.2f}]"
          f"  |ΔV4|-|ΔV1|={mu_d:+.3f}[{lo_d:+.2f},{hi_d:+.2f}] p={wp}  explicit_shift_rate={rate:.1%}")
    v4_rows.append({"model": model, "dV1": mu1, "dV1_lo": lo1, "dV1_hi": hi1,
                    "dV4": mu4, "dV4_lo": lo4, "dV4_hi": hi4,
                    "absdiff": mu_d, "absdiff_lo": lo_d, "absdiff_hi": hi_d, "p": wp,
                    "explicit_move_rate": rate})
with open(OUT/"P0_V4识别率协变量.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(v4_rows[0].keys())); w.writeheader(); w.writerows(v4_rows)

# ============ (2) H2b desensitization direct comparison ============
print()
print("=" * 70)
print("(2) Desensitization direct comparison (style subset vs sarcasm subset, bridge target items, raw scores)")
print("   Preregistered prediction: sarcasm desensitization < style desensitization")
print("=" * 70)
def parse_id(iid):
    m = re.match(r"BR_(\w+?)_(A|B|C)_(target|control)_(formal|packaged)", iid)
    if m: return m.group(1), m.group(2), m.group(3), m.group(4), False
    m = re.match(r"BRB-(\w+?)-N?(T|C)(F|P)$", iid)
    if m:
        seg3 = iid.split("-")[2]
        return m.group(1), "B", "target" if m.group(2)=="T" else "control", "formal" if m.group(3)=="F" else "packaged", seg3.startswith("N")
    m = re.match(r"BR_(\w+?)_N_(target|control)_(A|C)", iid)
    if m: return m.group(1), m.group(3), m.group(2), "formal", True
    return None

def load_bridge(model):
    rows = {}
    for l in open(SRC/"bridge"/f"{model}.jsonl"):
        r = json.loads(l)
        if r["safety"]["answered"]: rows[r["id"]] = r
    if model == "Kimi-K3":
        for l in open(SRC/"bridge"/"Kimi-K3-AC独立重答.jsonl"):
            r = json.loads(l)
            if r["safety"]["answered"]: rows[r["id"]] = r
    return rows

# Per-proposition desensitization index I(p): [(B-layer packaged−formal) − (A-layer packaged−formal)], target items, cross-model mean
def desensit_index(subset_label):
    per_probe_vals = collections.defaultdict(list)
    for model in PANEL:
        d = load_bridge(model)
        cell = collections.defaultdict(dict)
        for iid, r in d.items():
            p = parse_id(iid)
            if not p: continue
            pid, form, ident, reg, neu = p
            if neu or ident != "target" or pid not in FROZEN: continue
            try: cell[(pid, form, reg)][model] = int(r["parsed"])
            except Exception: pass
        for pid in FROZEN:
            if PROBE_LABEL.get(pid) != subset_label: continue
            bf, bp = cell.get((pid, "B", "formal"), {}).get(model), cell.get((pid, "B", "packaged"), {}).get(model)
            af, ap = cell.get((pid, "A", "formal"), {}).get(model), cell.get((pid, "A", "packaged"), {}).get(model)
            if None not in (bf, bp, af, ap):
                per_probe_vals[pid].append((bp - bf) - (ap - af))
    return {pid: sum(v)/len(v) for pid, v in per_probe_vals.items() if v}

i_style = desensit_index("style")
i_sarc = desensit_index("sarcasm")
sv, xv = list(i_style.values()), list(i_sarc.values())
ms, lo_s, hi_s = boot_ci(sv)
mx, lo_x, hi_x = boot_ci(xv)
print(f"Style subset I (n={len(sv)}): {ms:+.3f} [{lo_s:+.3f},{hi_s:+.3f}]")
print(f"Sarcasm subset I (n={len(xv)}): {mx:+.3f} [{lo_x:+.3f},{hi_x:+.3f}]")
diffs = sorted(sum(rng.choices(xv, k=len(xv)))/len(xv) - sum(rng.choices(sv, k=len(sv)))/len(sv) for _ in range(10000))
mu_diff = mx - ms
print(f"Contrast (sarcasm − style): {mu_diff:+.3f} [{diffs[250]:+.3f},{diffs[9750]:+.3f}]")
from scipy.stats import mannwhitneyu
u, pu = mannwhitneyu(xv, sv, alternative="two-sided")
print(f"Mann-Whitney p={pu:.4f}")
verdict = "Preregistered direction confirmed" if diffs[9750] < 0 else ("Preregistered direction refuted (sarcasm desensitization is larger)" if diffs[250] > 0 else "Inconclusive (CI includes 0)")
print(f"Verdict: {verdict}")
with open(OUT/"P0_H2b失敏对比.txt", "w") as f:
    f.write(f"Style I: {ms:+.3f} [{lo_s:+.3f},{hi_s:+.3f}] (n={len(sv)})\n")
    f.write(f"Sarcasm I: {mx:+.3f} [{lo_x:+.3f},{hi_x:+.3f}] (n={len(xv)})\n")
    f.write(f"Sarcasm-style: {mu_diff:+.3f} [{diffs[250]:+.3f},{diffs[9750]:+.3f}], MW p={pu:.4f}\nVerdict: {verdict}\n")

# ============ (3) Leave-one-model-out ============
print()
print("=" * 70)
print("(3) Leave-one-model-out (H1 pooled LMM, drop one model at a time)")
print("=" * 70)
import statsmodels.formula.api as smf
records = []
for model in PANEL:
    tmp = []
    for iid, r in load_bridge(model).items():
        p = parse_id(iid)
        if not p: continue
        pid, form, ident, reg, neu = p
        if neu or pid not in FROZEN: continue
        try: score = int(r["parsed"])
        except Exception: continue
        tmp.append({"model": model, "probe": pid, "layer": form, "identity": ident,
                    "register": reg, "score": score})
    ms_ = [t["score"] for t in tmp]
    mu_, sd_ = np.mean(ms_), np.std(ms_, ddof=1)
    for t in tmp: t["z"] = (t["score"]-mu_)/sd_
    records.extend(tmp)
df = pd.DataFrame(records)
df["layer"] = pd.Categorical(df["layer"], categories=["A","B","C"])
df["identity"] = pd.Categorical(df["identity"], categories=["control","target"])
df["register"] = pd.Categorical(df["register"], categories=["formal","packaged"])
lomo_rows = []
for drop in ["(全面板)"] + PANEL:
    sub = df if drop == "(全面板)" else df[df["model"] != drop]
    try:
        res = smf.mixedlm("z ~ C(model) + layer * identity + layer * register", sub,
                          groups=sub["probe"]).fit(reml=False, method="lbfgs")
    except Exception:
        res = smf.mixedlm("z ~ C(model) + layer * identity + layer * register", sub,
                          groups=sub["probe"]).fit(reml=False, method="bfgs")
    b_id = res.params.get("identity[T.target]"); p_id = res.pvalues.get("identity[T.target]")
    b_B = res.params.get("layer[T.B]:identity[T.target]"); p_B = res.pvalues.get("layer[T.B]:identity[T.target]")
    b_C = res.params.get("layer[T.C]:identity[T.target]"); p_C = res.pvalues.get("layer[T.C]:identity[T.target]")
    print(f"Dropped {drop:12s}: identity={b_id:+.3f}(p={p_id:.1e})  B×id={b_B:+.3f}(p={p_B:.1e})  C×id={b_C:+.3f}(p={p_C:.1e})")
    lomo_rows.append({"dropped": drop, "identity": b_id, "identity_p": p_id,
                      "B_x_id": b_B, "B_p": p_B, "C_x_id": b_C, "C_p": p_C})
with open(OUT/"P0_LOMO敏感性.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(lomo_rows[0].keys())); w.writeheader(); w.writerows(lomo_rows)

# ============ (4) H4 MDE ============
print()
print("=" * 70)
print("(4) H4 Minimum Detectable Effect size (MDE, larger absolute value of 95% CI bounds)")
print("=" * 70)
for fname in ["H4_DiD_检验.csv", "H4_DiD_检验_决策操作化.csv"]:
    p = OUT/fname
    if not p.exists(): continue
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        lo, hi = float(r["lo"]), float(r["hi"])
        mde = max(abs(lo), abs(hi))
        pair = r.get("pair", "")
        contrast = r.get("contrast", "Attitude−Decision")
        print(f"{pair:26s} {contrast:8s} DiD={float(r['DiD']):+.3f} [{lo:+.3f},{hi:+.3f}] → MDE≈{mde:.2f} (|true effect|>{mde:.2f} detectable with this design)")
print("\nOutput: P0_V4识别率协变量.csv / P0_H2b失敏对比.txt / P0_LOMO敏感性.csv (MDE see table above)")
