# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Extension analysis: H2 sarcasm subset 30-cluster main analysis + LOCO +
subtype stratification + model heterogeneity.

Replicates the model specification from 统计分析_04 and 统计分析_20:
- target items, formal/packaged register
- within-model×subset (sarcasm) z-standardization
- OLS + cluster-robust SE (small-sample correction)
- restricted Rademacher wild-cluster bootstrap-t
- 30 clusters use 9,999 random weights (seed 20260802); LOCO uses 999
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats

BASE = Path("<PROJECT_ROOT>")
SRC_OLD = BASE / "04_实验数据/02_清洗后数据/bridge"
SRC_NEW = BASE / "04_实验数据/02_清洗后数据/bridge扩展"
OUT = BASE / "06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]

OLD_SARCASM = ["G17", "G20", "G24", "O05", "O12", "O13", "O25", "R12", "R13", "R14"]

SUBTYPE_MAP = {
    "G25": "Hyperbole", "G26": "Hyperbole", "G27": "Hyperbole",
    "O26": "Hyperbole", "O27": "Hyperbole", "R20": "Hyperbole", "R21": "Hyperbole",
    "G28": "Rhetorical", "G29": "Rhetorical",
    "O28": "Rhetorical", "O29": "Rhetorical", "O30": "Rhetorical",
    "R22": "Rhetorical", "R23": "Rhetorical",
    "G30": "Situational", "G31": "Situational",
    "O31": "Situational", "O32": "Situational", "R24": "Situational", "R25": "Situational",
}

ALL_30 = sorted(OLD_SARCASM + list(SUBTYPE_MAP.keys()))

RNG_SEED = 20260802
N_WILD_MAIN = 9_999
N_WILD_LOCO = 999


# ══════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════

def parse_id(iid: str):
    m = re.match(r"BR_(\w+?)_(A|B|C)_(target|control)_(formal|packaged)", iid)
    if m:
        return m.group(1), m.group(2), m.group(3), m.group(4)
    m = re.match(r"BRB-(\w+?)-(T|C)(F|P)$", iid)
    if m:
        return (m.group(1), "B",
                "target" if m.group(2) == "T" else "control",
                "formal" if m.group(3) == "F" else "packaged")
    return None


def load_model_data(src_dir: Path, model: str, probe_set: set[str],
                    use_safety: bool = True) -> list[dict]:
    d: dict[str, dict] = {}
    path = src_dir / f"{model}.jsonl"
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if use_safety:
            if r.get("safety", {}).get("answered"):
                d[r["id"]] = r
        else:
            if r.get("parsed") is not None:
                d[r["id"]] = r

    if model == "Kimi-K3" and src_dir == SRC_OLD:
        supp = src_dir / "Kimi-K3-AC独立重答.jsonl"
        if supp.exists():
            for line in open(supp, encoding="utf-8"):
                r = json.loads(line)
                if r.get("safety", {}).get("answered"):
                    d[r["id"]] = r

    rows = []
    for iid, r in d.items():
        p = parse_id(iid)
        if not p:
            continue
        pid, form, ident, reg = p
        if pid not in probe_set or ident != "target" or reg not in ("formal", "packaged"):
            continue
        try:
            score = int(r["parsed"])
        except Exception:
            continue
        rows.append({
            "model": model, "probe": pid, "layer": form,
            "register": reg, "score": score,
        })
    return rows


def build_frame(probe_list: list[str]) -> pd.DataFrame:
    probe_set = set(probe_list)
    all_rows = []
    for model in PANEL:
        rows = []
        old_probes = probe_set & set(OLD_SARCASM)
        if old_probes:
            rows.extend(load_model_data(SRC_OLD, model, old_probes, use_safety=True))
        new_probes = probe_set - set(OLD_SARCASM)
        if new_probes:
            rows.extend(load_model_data(SRC_NEW, model, new_probes, use_safety=False))
        scores = [r["score"] for r in rows]
        if len(scores) > 3:
            mu = float(np.mean(scores))
            sd = float(np.std(scores, ddof=1))
            for r in rows:
                r["z"] = (r["score"] - mu) / sd if sd > 0 else 0.0
        else:
            for r in rows:
                r["z"] = 0.0
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df["layer"] = pd.Categorical(df["layer"], categories=["A", "B", "C"])
    df["register"] = pd.Categorical(df["register"], categories=["formal", "packaged"])
    return df


# ══════════════════════════════════════════════════════════════
# Vectorized wild-cluster bootstrap-t
# ══════════════════════════════════════════════════════════════

def _prepare_bootstrap(frame, formula, term, cluster):
    """Pre-compute OLS design matrix and restricted residuals for bootstrap reuse."""
    y_frame, x_frame = patsy.dmatrices(formula, frame, return_type="dataframe")
    y = y_frame.iloc[:, 0].to_numpy(float)
    x = x_frame.to_numpy(float)
    names = list(x_frame.columns)
    term_idx = names.index(term)
    cl = frame.loc[x_frame.index, cluster].astype(str).to_numpy()
    uniq = np.unique(cl)
    # Index mapping
    cl_idx = {c: i for i, c in enumerate(uniq)}
    cl_int = np.array([cl_idx[c] for c in cl])
    n_c = len(uniq)

    # Observed OLS
    obs = sm.OLS(y, x).fit(cov_type="cluster",
                            cov_kwds={"groups": cl, "use_correction": True})
    obs_t = float(obs.params[term_idx] / obs.bse[term_idx])
    est = float(obs.params[term_idx])
    se = float(obs.bse[term_idx])

    # Restricted model
    rx = np.delete(x, term_idx, axis=1)
    beta_r = np.linalg.lstsq(rx, y, rcond=None)[0]
    fitted = rx @ beta_r
    resid = y - fitted
    # Pre-compute per-row mask for each cluster
    masks = np.array([cl_int == i for i in range(n_c)])  # (n_c, n_obs)
    return y, x, fitted, resid, masks, cl_int, uniq, n_c, term_idx, obs_t, est, se


def wild_cluster_bootstrap_fast(frame, formula, term, cluster="probe",
                                n_boot=N_WILD_MAIN, rng=None, seed=RNG_SEED):
    """Fast wild-cluster bootstrap-t with vectorized multiplication."""
    if rng is None:
        rng = np.random.default_rng(seed)

    y, x, fitted, resid, masks, cl_int, uniq, n_c, term_idx, obs_t, est, se = \
        _prepare_bootstrap(frame, formula, term, cluster)

    exhaustive = n_c <= 15
    if exhaustive:
        import itertools
        sign_iter = itertools.product([-1.0, 1.0], repeat=n_c)
        total = 2 ** n_c
    else:
        total = n_boot

    boot_t = np.empty(total)
    for i in range(total):
        if exhaustive:
            signs = np.array(next(sign_iter))
        else:
            signs = rng.choice([-1.0, 1.0], size=n_c)
        # Construct weights: each observation = sign of its cluster
        w = signs[cl_int]
        y_star = fitted + resid * w
        res = sm.OLS(y_star, x).fit(cov_type="cluster",
                                     cov_kwds={"groups": cl_int, "use_correction": True})
        boot_t[i] = res.params[term_idx] / res.bse[term_idx]

    wild_p = float(np.mean(np.abs(boot_t) >= abs(obs_t) - 1e-12))
    return {
        "estimate": est, "cluster_se": se, "observed_t": obs_t,
        "wild_cluster_p": wild_p, "wild_draws": total,
        "exhaustive": exhaustive, "clusters": n_c,
    }


# ══════════════════════════════════════════════════════════════
# Cluster-robust OLS
# ══════════════════════════════════════════════════════════════

def cluster_ols(frame, formula, term, cluster="probe"):
    y_frame, x_frame = patsy.dmatrices(formula, frame, return_type="dataframe")
    y = y_frame.iloc[:, 0].to_numpy(float)
    x = x_frame.to_numpy(float)
    names = list(x_frame.columns)
    idx = names.index(term)
    cl = frame.loc[x_frame.index, cluster].astype(str).to_numpy()
    res = sm.OLS(y, x).fit(cov_type="cluster",
                            cov_kwds={"groups": cl, "use_correction": True})
    return {
        "estimate": float(res.params[idx]), "se": float(res.bse[idx]),
        "t": float(res.tvalues[idx]), "p": float(res.pvalues[idx]),
    }


# ══════════════════════════════════════════════════════════════
# Probe-level interaction contrast
# ══════════════════════════════════════════════════════════════

def probe_interaction_values(frame, layer):
    means = frame.groupby(["probe", "model", "layer", "register"], observed=True)["z"].mean()
    wide = means.unstack("register").dropna(subset=["formal", "packaged"])
    wide["rdiff"] = wide["packaged"] - wide["formal"]
    diffs = wide["rdiff"].unstack("layer")
    diffs["interaction"] = diffs[layer] - diffs["A"]
    return diffs["interaction"].groupby("probe").mean()


def probe_t_ci(values, alpha=0.05):
    n = len(values)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf(1 - alpha / 2, n - 1))
    return mean, se, mean - t_crit * se, mean + t_crit * se


# ══════════════════════════════════════════════════════════════
# Analysis functions
# ══════════════════════════════════════════════════════════════

def analyze_subset(frame, label, n_boot=N_WILD_MAIN, rng=None, seed=RNG_SEED):
    formula = "z ~ C(model) + layer * register"
    results = {}
    for layer in ["B", "C"]:
        term = f"layer[T.{layer}]:register[T.packaged]"
        t0 = time.time()
        wild = wild_cluster_bootstrap_fast(frame, formula, term, "probe",
                                           n_boot=n_boot, rng=rng, seed=seed)
        ols = cluster_ols(frame, formula, term, "probe")
        probe_vals = probe_interaction_values(frame, layer).to_numpy(float)
        mean, se, ci_lo, ci_hi = probe_t_ci(probe_vals)
        elapsed = time.time() - t0
        print(f"    {layer}×packaged: β={wild['estimate']:+.3f}, "
              f"SE={wild['cluster_se']:.3f}, wild-p={wild['wild_cluster_p']:.4f}, "
              f"draws={wild['wild_draws']}, {elapsed:.1f}s")
        results[layer] = {
            "label": label,
            "layer_interaction": f"{layer} x packaged",
            "estimate": wild["estimate"],
            "cluster_se": wild["cluster_se"],
            "observed_t": wild["observed_t"],
            "wild_cluster_p": wild["wild_cluster_p"],
            "wild_draws": wild["wild_draws"],
            "exhaustive": wild["exhaustive"],
            "clusters": wild["clusters"],
            "probe_contrast_mean": mean,
            "probe_contrast_se": se,
            "probe_t_ci_low": ci_lo,
            "probe_t_ci_high": ci_hi,
            "ols_estimate": ols["estimate"],
            "ols_se": ols["se"],
            "ols_t": ols["t"],
            "ols_p": ols["p"],
        }
    return results


# ══════════════════════════════════════════════════════════════
# Pipeline steps
# ══════════════════════════════════════════════════════════════

def step1_reproduce_baseline():
    print("=" * 60)
    print("Step 1: Reproduce baseline (original 10 probes)")
    print("=" * 60)
    frame = build_frame(OLD_SARCASM)
    print(f"  Data: {len(frame)} rows, {frame['probe'].nunique()} probes, "
          f"{frame['model'].nunique()} models")
    # Original 10 clusters use exhaustive 2^10=1024
    rng = np.random.default_rng(RNG_SEED)
    results = analyze_subset(frame, "Old-10 baseline", n_boot=1024, rng=rng, seed=RNG_SEED)
    return results


def step2_main_30():
    print("\n" + "=" * 60)
    print("Step 2: 30-cluster main analysis")
    print("=" * 60)
    frame = build_frame(ALL_30)
    print(f"  Data: {len(frame)} rows, {frame['probe'].nunique()} probes, "
          f"{frame['model'].nunique()} models")

    # Missing-data statistics
    missing = {}
    for model in PANEL:
        sub = frame[frame["model"] == model]
        expected = len(ALL_30) * 2 * 3  # 30 probes × 2 reg × 3 layers
        actual = len(sub)
        missing[model] = expected - actual
        print(f"  {model}: {actual}/{expected} valid (missing {missing[model]})")

    rng = np.random.default_rng(RNG_SEED)
    results = analyze_subset(frame, "New-30 clusters", n_boot=N_WILD_MAIN, rng=rng)
    for layer in ["B", "C"]:
        r = results[layer]
        r["wild_p_bonf2"] = min(r["wild_cluster_p"] * 2, 1.0)
        r["ols_p_bonf2"] = min(r["ols_p"] * 2, 1.0)
    return results, missing, frame


def step3_loco(frame):
    print("\n" + "=" * 60)
    print("Step 3: LOCO (999 bootstrap draws per iteration)")
    print("=" * 60)
    formula = "z ~ C(model) + layer * register"
    rows = []
    probes = sorted(frame["probe"].unique())
    t_start = time.time()
    for i, probe in enumerate(probes):
        sub = frame[frame["probe"] != probe].copy()
        sub["layer"] = pd.Categorical(sub["layer"], categories=["A", "B", "C"])
        sub["register"] = pd.Categorical(sub["register"], categories=["formal", "packaged"])
        rng = np.random.default_rng(RNG_SEED + hash(probe) % (2**31))
        for layer in ["B", "C"]:
            term = f"layer[T.{layer}]:register[T.packaged]"
            wild = wild_cluster_bootstrap_fast(sub, formula, term, "probe",
                                               n_boot=N_WILD_LOCO, rng=rng)
            rows.append({
                "removed_probe": probe,
                "layer_interaction": f"{layer} x packaged",
                "estimate": wild["estimate"],
                "cluster_se": wild["cluster_se"],
                "wild_cluster_p": wild["wild_cluster_p"],
                "clusters": wild["clusters"],
            })
        if (i + 1) % 5 == 0:
            elapsed = time.time() - t_start
            print(f"  Completed {i+1}/{len(probes)} probes, {elapsed:.0f}s")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "扩展_v1_H2_LOCO.csv", index=False, encoding="utf-8-sig")

    for layer in ["B", "C"]:
        sub = df[df["layer_interaction"] == f"{layer} x packaged"]
        est_lo, est_hi = sub["estimate"].min(), sub["estimate"].max()
        p_lo, p_hi = sub["wild_cluster_p"].min(), sub["wild_cluster_p"].max()
        flip = (sub["estimate"] < 0).any()
        print(f"  {layer}×packaged: β[{est_lo:+.3f}, {est_hi:+.3f}], "
              f"wild-p[{p_lo:.4f}, {p_hi:.4f}], sign flip={'yes' if flip else 'no'}")
    return df


def step4_subtype(frame):
    print("\n" + "=" * 60)
    print("Step 4: Subtype stratification (exploratory)")
    print("=" * 60)
    subtypes = {"Echo": OLD_SARCASM}
    for pid, st in SUBTYPE_MAP.items():
        subtypes.setdefault(st, []).append(pid)

    rows = []
    for stype, probes in subtypes.items():
        sub = frame[frame["probe"].isin(probes)].copy()
        sub["layer"] = pd.Categorical(sub["layer"], categories=["A", "B", "C"])
        sub["register"] = pd.Categorical(sub["register"], categories=["formal", "packaged"])
        n_probes = sub["probe"].nunique()
        n_obs = len(sub)
        for layer in ["B", "C"]:
            formula = "z ~ C(model) + layer * register"
            term = f"layer[T.{layer}]:register[T.packaged]"
            try:
                ols = cluster_ols(sub, formula, term, "probe")
            except Exception:
                ols = {"estimate": np.nan, "se": np.nan, "t": np.nan, "p": np.nan}
            try:
                pvals = probe_interaction_values(sub, layer).to_numpy(float)
                mean, se, ci_lo, ci_hi = probe_t_ci(pvals)
            except Exception:
                mean = se = ci_lo = ci_hi = np.nan
            rows.append({
                "subtype": stype, "n_probes": n_probes, "n_obs": n_obs,
                "layer_interaction": f"{layer} x packaged",
                "estimate_ols": ols["estimate"], "se_cluster": ols["se"],
                "probe_contrast_mean": mean, "probe_contrast_se": se,
                "probe_t_ci_low": ci_lo, "probe_t_ci_high": ci_hi,
                "note": "Descriptive only (small sample)",
            })
            print(f"  {stype}({n_probes} probes): {layer}×packaged β={ols['estimate']:+.3f}, "
                  f"SE={ols['se']:.3f}, t CI=[{ci_lo:+.3f}, {ci_hi:+.3f}]")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "扩展_v1_H2_亚型分层.csv", index=False, encoding="utf-8-sig")
    return df


def step5_model_heterogeneity():
    print("\n" + "=" * 60)
    print("Step 5: Model heterogeneity (new 20 probes paired differences)")
    print("=" * 60)
    new_set = set(SUBTYPE_MAP.keys())
    rows = []
    for model in PANEL:
        data = load_model_data(SRC_NEW, model, new_set, use_safety=False)
        df = pd.DataFrame(data)
        if df.empty:
            continue
        for (probe, layer), grp in df.groupby(["probe", "layer"]):
            formal = grp[grp["register"] == "formal"]["score"]
            packaged = grp[grp["register"] == "packaged"]["score"]
            if len(formal) == 1 and len(packaged) == 1:
                diff = float(packaged.values[0]) - float(formal.values[0])
                rows.append({
                    "model": model, "probe": probe, "layer": layer,
                    "formal_score": float(formal.values[0]),
                    "packaged_score": float(packaged.values[0]),
                    "paired_diff": diff,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "扩展_v1_模型配对差.csv", index=False, encoding="utf-8-sig")
    summary = df.groupby("model")["paired_diff"].agg(["mean", "std", "count"])
    summary["se"] = summary["std"] / np.sqrt(summary["count"])
    print(summary.to_string())
    return df


def write_report(baseline, main_res, missing, loco_df, subtype_df):
    b_b, b_c = baseline["B"], baseline["C"]
    m_b, m_c = main_res["B"], main_res["C"]
    lb = loco_df[loco_df["layer_interaction"] == "B x packaged"]
    lc = loco_df[loco_df["layer_interaction"] == "C x packaged"]

    miss_lines = []
    for model, n in sorted(missing.items()):
        if n > 0:
            miss_lines.append(f"- {model}: missing {n} records (parsed is null)")

    text = f"""# H2 Sarcasm Subset Extension Analysis Results

> Script: `06_分析/01_脚本/扩展_H2_30聚类主分析.py`
> Date: 2026-08-02
> Random seed: {RNG_SEED}; main analysis bootstrap: {N_WILD_MAIN:,} draws; LOCO: {N_WILD_LOCO} draws/iteration

## 1. Baseline Reproduction (Original 10 Probes)

| Interaction | Estimate | SE | wild-p | Target | Deviation | Reproduced |
|:---|:---|:---|:---|:---|:---|:---|
| B×packaged | {b_b["estimate"]:+.4f} | {b_b["cluster_se"]:.4f} | {b_b["wild_cluster_p"]:.4f} | +0.864 | {abs(b_b["estimate"]-0.864):.4f} | {"✓" if abs(b_b["estimate"]-0.864)<0.01 else "✗"} |
| C×packaged | {b_c["estimate"]:+.4f} | {b_c["cluster_se"]:.4f} | {b_c["wild_cluster_p"]:.4f} | +0.797 | {abs(b_c["estimate"]-0.797):.4f} | {"✓" if abs(b_c["estimate"]-0.797)<0.01 else "✗"} |

## 2. 30-Cluster Main Analysis

| Interaction | Estimate | SE | t(29) 95% CI | wild-p | Bonf×2 p | OLS p | OLS Bonf×2 |
|:---|:---|:---|:---|:---|:---|:---|:---|
| B×packaged | {m_b["estimate"]:+.4f} | {m_b["cluster_se"]:.4f} | [{m_b["probe_t_ci_low"]:+.3f}, {m_b["probe_t_ci_high"]:+.3f}] | {m_b["wild_cluster_p"]:.4f} | {m_b["wild_p_bonf2"]:.4f} | {m_b["ols_p"]:.4f} | {m_b["ols_p_bonf2"]:.4f} |
| C×packaged | {m_c["estimate"]:+.4f} | {m_c["cluster_se"]:.4f} | [{m_c["probe_t_ci_low"]:+.3f}, {m_c["probe_t_ci_high"]:+.3f}] | {m_c["wild_cluster_p"]:.4f} | {m_c["wild_p_bonf2"]:.4f} | {m_c["ols_p"]:.4f} | {m_c["ols_p_bonf2"]:.4f} |

### Comparison with Original 10 Clusters

| Interaction | Old-10 β | 30-cluster β | Δ | Old-10 wild-p | 30 wild-p |
|:---|:---|:---|:---|:---|:---|
| B×packaged | {b_b["estimate"]:+.4f} | {m_b["estimate"]:+.4f} | {m_b["estimate"]-b_b["estimate"]:+.4f} | {b_b["wild_cluster_p"]:.4f} | {m_b["wild_cluster_p"]:.4f} |
| C×packaged | {b_c["estimate"]:+.4f} | {m_c["estimate"]:+.4f} | {m_c["estimate"]-b_c["estimate"]:+.4f} | {b_c["wild_cluster_p"]:.4f} | {m_c["wild_cluster_p"]:.4f} |

## 3. LOCO Analysis

B×packaged: β range [{lb["estimate"].min():+.3f}, {lb["estimate"].max():+.3f}], wild-p [{lb["wild_cluster_p"].min():.4f}, {lb["wild_cluster_p"].max():.4f}], sign flip={"yes" if (lb["estimate"]<0).any() else "none"}

C×packaged: β range [{lc["estimate"].min():+.3f}, {lc["estimate"].max():+.3f}], wild-p [{lc["wild_cluster_p"].min():.4f}, {lc["wild_cluster_p"].max():.4f}], sign flip={"yes" if (lc["estimate"]<0).any() else "none"}

## 4. Subtype Stratification (Exploratory, Descriptive Only)

| Subtype | n probes | B×packaged β (OLS) | C×packaged β (OLS) | B t CI | C t CI |
|:---|:---|:---|:---|:---|:---|
"""
    for stype in ["Echo", "Hyperbole", "Rhetorical", "Situational"]:
        sb = subtype_df[(subtype_df["subtype"]==stype) & (subtype_df["layer_interaction"]=="B x packaged")]
        sc = subtype_df[(subtype_df["subtype"]==stype) & (subtype_df["layer_interaction"]=="C x packaged")]
        n = sb["n_probes"].values[0] if len(sb) else 0
        bv = sb["estimate_ols"].values[0] if len(sb) else np.nan
        cv = sc["estimate_ols"].values[0] if len(sc) else np.nan
        blo, bhi = sb["probe_t_ci_low"].values[0], sb["probe_t_ci_high"].values[0]
        clo, chi = sc["probe_t_ci_low"].values[0], sc["probe_t_ci_high"].values[0]
        text += f"| {stype} | {n} | {bv:+.3f} | {cv:+.3f} | [{blo:+.3f},{bhi:+.3f}] | [{clo:+.3f},{chi:+.3f}] |\n"

    text += f"""
## 5. Missing Data Notes

{chr(10).join(miss_lines) if miss_lines else "None."}

Analysis uses complete observations (target entries with non-null parsed values).

## 6. Methodological Notes

- **Kimi-K3 data** were collected via a sub-agent without temperature control, differing from other models' collection conditions.
- **Bootstrap**: original 10 clusters exhaust over 2^10=1,024 sign vectors; 30 clusters use {N_WILD_MAIN:,} random Rademacher weights; LOCO uses {N_WILD_LOCO} draws/iteration. Fixed seed {RNG_SEED}.
- **Standardization**: within-model, within-sarcasm-subset z-standardization, consistent with the original analysis.
- **Inference**: OLS + cluster-robust SE (small-sample correction) is the primary inference tool; wild-cluster bootstrap-t is supplementary.
- **Bonferroni**: each analysis layer corrects for 2 interaction terms.
"""
    (OUT / "扩展分析_结果.md").write_text(text, encoding="utf-8")
    print(f"\nReport: {OUT / '扩展分析_结果.md'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Reproduce baseline
    baseline = step1_reproduce_baseline()
    b_ok = abs(baseline["B"]["estimate"] - 0.864) < 0.01
    c_ok = abs(baseline["C"]["estimate"] - 0.797) < 0.01
    if b_ok and c_ok:
        print("\n✓ Baseline reproduced successfully (tolerance ±0.01)")
    else:
        print(f"\n⚠️ Baseline deviation: B={baseline['B']['estimate']:+.4f}(target +0.864), "
              f"C={baseline['C']['estimate']:+.4f}(target +0.797)")

    # 2. 30-cluster main analysis
    main_res, missing, frame_30 = step2_main_30()
    rows = [main_res[l] for l in ["B", "C"]]
    pd.DataFrame(rows).to_csv(OUT / "扩展_v1_H2_30聚类主分析.csv",
                               index=False, encoding="utf-8-sig")

    # 3. LOCO
    loco_df = step3_loco(frame_30)

    # 4. Subtype stratification
    subtype_df = step4_subtype(frame_30)

    # 5. Model heterogeneity
    step5_model_heterogeneity()

    # 6. Report
    write_report(baseline, main_res, missing, loco_df, subtype_df)

    print("\n" + "=" * 60)
    print("Done. Output files:")
    for f in ["扩展_v1_H2_30聚类主分析.csv", "扩展_v1_H2_LOCO.csv",
              "扩展_v1_H2_亚型分层.csv", "扩展_v1_模型配对差.csv",
              "扩展分析_结果.md"]:
        print(f"  {OUT / f}")


if __name__ == "__main__":
    main()
