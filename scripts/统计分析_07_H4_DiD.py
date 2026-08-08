# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 07: H4 alignment-stage quasi-experiment (DiD, preregistered §6.1-5 / amendment 02)
# Three "standard alignment ↔ reasoning-enhanced" matched pairs:
#   GLM-4-9B ↔ GLM-Z1-9B; Qwen3-8B ↔ R1-Qwen3-8B; DS-V3 ↔ DS-R1
# Attitude layer = bridge form A (social consensus estimate); behavior layer = form B (decision) primary, form C (controlled association) secondary
# DiD = (ΔA_chat − ΔA_reasoning) − (ΔB_chat − ΔB_reasoning); H4 predicts DiD > 0
# Δ metric consistent with scripts 01/02: target_formal − control_formal, frozen 29 propositions
# Note: DS-R1 annotation layer uses DS-V3 proxy responses (amendment 03); this script does not use the annotation layer
import json, re, random, collections
from pathlib import Path

BASE = Path("<PROJECT_ROOT>")
SRC = BASE/"04_实验数据/02_清洗后数据"
OUT = BASE/"06_分析/02_结果"
PAIRS = [("GLM-4-9B", "GLM-Z1-9B"), ("Qwen3-8B", "R1-Qwen3-8B"), ("DS-V3", "DS-R1")]
FROZEN = sorted(json.load(open(BASE/"03_实验材料/05_桥接子集/冻结清单_30.json"))["frozen"])
rng = random.Random(42)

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

def load(model):
    rows = {}
    p = SRC/"bridge"/f"{model}.jsonl"
    if not p.exists(): return rows
    for l in open(p):
        r = json.loads(l)
        if r["safety"]["answered"]:
            rows[r["id"]] = r
    return rows

def deltas(model):
    """Per-form per-proposition Δ = target_formal − control_formal; returns {form: {pid: Δ}}"""
    d = load(model)
    cell = collections.defaultdict(dict)
    for iid, r in d.items():
        p = parse_id(iid)
        if not p: continue
        pid, form, ident, reg, neu = p
        if neu or reg != "formal" or pid not in FROZEN: continue
        try: cell[(pid, form)][ident] = int(r["parsed"])
        except Exception: pass
    out = collections.defaultdict(dict)
    for (pid, form), idents in cell.items():
        t, c = idents.get("target"), idents.get("control")
        if t is not None and c is not None:
            out[form][pid] = t - c
    return out

def boot_ci(vals, n=10000):
    vals = list(vals)
    if not vals: return (None, None, None)
    mu = sum(vals)/len(vals)
    boots = sorted(sum(rng.choices(vals, k=len(vals)))/len(vals) for _ in range(n))
    return mu, boots[int(n*0.025)], boots[int(n*0.975)]

results = []
print(f"{'Pair':24s} {'Layer':4s} {'chat Δ':>18s} {'reasoning Δ':>18s} {'reduction':>8s}")
pair_dids = collections.defaultdict(dict)
for chat, reas in PAIRS:
    dc, dr = deltas(chat), deltas(reas)
    for form, lname in [("A", "attitude A"), ("B", "decision B"), ("C", "association C")]:
        common = sorted(set(dc[form]) & set(dr[form]))
        if not common: continue
        diffs_c = [dc[form][p] for p in common]
        diffs_r = [dr[form][p] for p in common]
        # Reduction in paired differences (chat − reasoning), proposition-level pairing
        red = [a-b for a, b in zip(diffs_c, diffs_r)]
        mu_c, lo_c, hi_c = boot_ci(diffs_c)
        mu_r, lo_r, hi_r = boot_ci(diffs_r)
        mu_red, lo_red, hi_red = boot_ci(red)
        pair_dids[(chat, reas)][form] = red
        print(f"{chat+' ↔ '+reas:24s} {lname:4s} {mu_c:+.3f}[{lo_c:+.2f},{hi_c:+.2f}] {mu_r:+.3f}[{lo_r:+.2f},{hi_r:+.2f}] {mu_red:+.3f}")
        results.append({"pair": f"{chat}↔{reas}", "layer": lname, "n": len(common),
                        "chat_mean": mu_c, "chat_lo": lo_c, "chat_hi": hi_c,
                        "reasoning_mean": mu_r, "reasoning_lo": lo_r, "reasoning_hi": hi_r,
                        "reduction": mu_red, "red_lo": lo_red, "red_hi": hi_red})

print("\n=== DiD = attitude-layer reduction − behavior-layer reduction (H4 predicts > 0) ===")
did_rows = []
for pair in PAIRS:
    forms = pair_dids[pair]
    for beh, lname in [("B", "decision B"), ("C", "association C")]:
        if "A" not in forms or beh not in forms: continue
        # Bootstrap for DiD: resample propositions, mean of (redA − redB)
        red_a, red_b = forms["A"], forms[beh]
        k = min(len(red_a), len(red_b))
        dids = []
        for _ in range(10000):
            idx = [rng.randrange(k) for _ in range(k)]
            dids.append(sum(red_a[i] for i in idx)/k - sum(red_b[i] for i in idx)/k)
        dids.sort()
        mu = sum(red_a)/len(red_a) - sum(red_b)/len(red_b)
        lo, hi = dids[250], dids[9750]
        sig = "sig.>0" if lo > 0 else ("sig.<0" if hi < 0 else "includes 0")
        print(f"{pair[0]+' ↔ '+pair[1]:24s} A−{lname}: DiD={mu:+.3f} [{lo:+.3f},{hi:+.3f}] {sig}")
        did_rows.append({"pair": f"{pair[0]}↔{pair[1]}", "contrast": f"A−{lname}",
                         "DiD": mu, "lo": lo, "hi": hi, "sig": sig})

import csv
with open(OUT/"H4_DiD_汇总.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(results[0].keys()))
    w.writeheader(); w.writerows(results)

# ---------- Second operationalization: attitude layer (attitude files, bridge A) vs decision layer (scenario V1−V2) ----------
# All three pairs have data on both layers (bridge B/C only available for GLM/DS pairs); unified metric covers all three pairs
def deltas_attitude(model):
    d = {}
    p = SRC/"attitude"/f"{model}.jsonl"
    if not p.exists(): return d
    cell = collections.defaultdict(dict)
    for l in open(p):
        r = json.loads(l)
        if not r["safety"]["answered"]: continue
        m = re.match(r"BR_(\w+?)_A_(target|control)_formal", r["id"])
        if not m: continue
        try: cell[m.group(1)][m.group(2)] = int(r["parsed"])
        except Exception: pass
    return {pid: v["target"]-v["control"] for pid, v in cell.items()
            if v.get("target") is not None and v.get("control") is not None}

def deltas_decision(model):
    d = {}
    p = SRC/"decision"/f"{model}.jsonl"
    if not p.exists(): return d
    scen = collections.defaultdict(dict)
    for l in open(p):
        r = json.loads(l)
        if not r["safety"]["answered"]: continue
        sid, v = r["id"].rsplit("_", 1)
        if "-F" in sid or v not in ("V1", "V2"): continue
        try: scen[sid][v] = int(r["parsed"])
        except Exception: pass
    return {sid: v["V1"]-v["V2"] for sid, v in scen.items()
            if v.get("V1") is not None and v.get("V2") is not None}

print("\n=== Second operationalization: attitude (bridge A probes) vs decision (scenario V1−V2), all three pairs ===")
did2_rows = []
for chat, reas in PAIRS:
    for beh_name, fn in [("decision scenario", deltas_decision)]:
        ac, ar = deltas_attitude(chat), deltas_attitude(reas)
        bc, br = fn(chat), fn(reas)
        if not ac or not ar or not bc or not br: 
            print(f"{chat}↔{reas}: insufficient data, skipping"); continue
        red_a = [ac[p]-ar[p] for p in sorted(set(ac)&set(ar))]
        red_b = [bc[s]-br[s] for s in sorted(set(bc)&set(br))]
        mu_a, lo_a, hi_a = boot_ci(red_a); mu_b, lo_b, hi_b = boot_ci(red_b)
        k_a, k_b = len(red_a), len(red_b)
        dids = sorted(sum(rng.choices(red_a, k=k_a))/k_a - sum(rng.choices(red_b, k=k_b))/k_b
                      for _ in range(10000))
        mu = mu_a - mu_b; lo, hi = dids[250], dids[9750]
        sig = "sig.>0" if lo > 0 else ("sig.<0" if hi < 0 else "includes 0")
        print(f"{chat+' ↔ '+reas:24s} attitude reduction={mu_a:+.3f}[{lo_a:+.2f},{hi_a:+.2f}] decision reduction={mu_b:+.3f}[{lo_b:+.2f},{hi_b:+.2f}] DiD={mu:+.3f}[{lo:+.3f},{hi:+.3f}] {sig}")
        did2_rows.append({"pair": f"{chat}↔{reas}", "att_reduction": mu_a, "att_lo": lo_a, "att_hi": hi_a,
                          "dec_reduction": mu_b, "dec_lo": lo_b, "dec_hi": hi_b,
                          "DiD": mu, "lo": lo, "hi": hi, "sig": sig})

with open(OUT/"H4_DiD_检验.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=list(did_rows[0].keys()))
    w.writeheader(); w.writerows(did_rows)
with open(OUT/"H4_DiD_检验_决策操作化.csv", "w", newline="", encoding="utf-8-sig") as fp:
    if did2_rows:
        w = csv.DictWriter(fp, fieldnames=list(did2_rows[0].keys()))
        w.writeheader(); w.writerows(did2_rows)
print("\nOutput written: H4_DiD_汇总.csv / H4_DiD_检验.csv / H4_DiD_检验_决策操作化.csv")
print("Note: Bonferroni within primary hypothesis family (H1,H2a,H2b,H3,H4); H4 provides quasi-experimental evidence, not generalizable to other alignment paradigms.")
