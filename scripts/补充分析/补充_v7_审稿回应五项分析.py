# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Supplementary analysis v7: Five statistical analyses in response to reviewer comments.
All new results are written to 06_分析/02_结果/ with prefix '补充_v7_'.
No existing files are modified.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path("<PROJECT_ROOT>")
SRC = BASE / "04_实验数据/02_清洗后数据"
OUT = BASE / "06_分析/02_结果"
SCRIPT19 = BASE / "06_分析/01_脚本/统计分析_19_P0统计核销.py"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
FROZEN = sorted(
    json.load(open(BASE / "03_实验材料/05_桥接子集/冻结清单_30.json"))["frozen"]
)

# Probe labels
PROBE_LABEL = {}
for line in open(
    BASE / "03_实验材料/01_态度层_探针集v1/附录-探针材料_73条.md", encoding="utf-8"
):
    m = re.match(r"\| ((?:G|R|O)\d{2}) \| [^|]+\|", line)
    if m:
        cells = [c.strip() for c in line.split("|")]
        PROBE_LABEL[m.group(1)] = (
            "style"
            if "\u2713" in cells[-4]
            else ("sarcasm" if "\u2713" in cells[-3] else "positive")
        )

SARCM_PROBES = sorted(
    p for p in FROZEN if PROBE_LABEL.get(p) == "sarcasm"
)  # 10 probes


# ---------------------------------------------------------------------------
# Helper: load p0 module (script 19) for build_bridge()
# ---------------------------------------------------------------------------
def load_p0_module():
    spec = importlib.util.spec_from_file_location("p0_reconciliation", SCRIPT19)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Helper: probe-level interaction contrast (from script 20)
# ---------------------------------------------------------------------------
def probe_interaction_values(frame: pd.DataFrame, layer: str) -> pd.Series:
    """Compute per-probe (layer-A) register-difference interaction."""
    means = frame.groupby(
        ["probe", "model", "layer", "register"], observed=True
    )["z_h2"].mean()
    wide = means.unstack("register").dropna(subset=["formal", "packaged"])
    wide["register_difference"] = wide["packaged"] - wide["formal"]
    differences = wide["register_difference"].unstack("layer")
    differences["interaction"] = differences[layer] - differences["A"]
    return differences["interaction"].groupby("probe").mean()


# ---------------------------------------------------------------------------
# Helper: exact sign-flip (exhaustive Rademacher, 2^k)
# ---------------------------------------------------------------------------
def exact_sign_flip(values: np.ndarray) -> float:
    observed = abs(values.mean())
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(values))))
    null_statistics = np.abs((signs * values).mean(axis=1))
    return float(np.mean(null_statistics >= observed - 1e-12))


# ---------------------------------------------------------------------------
# Helper: wild-cluster bootstrap-t (restricted Rademacher, exhaustive)
# ---------------------------------------------------------------------------
def wild_cluster_bootstrap_t(
    frame: pd.DataFrame, formula: str, term: str, cluster: str
) -> dict:
    y_frame, x_frame = patsy.dmatrices(formula, frame, return_type="dataframe")
    y = y_frame.iloc[:, 0].to_numpy(float)
    x = x_frame.to_numpy(float)
    names = list(x_frame.columns)
    term_index = names.index(term)
    clusters = frame.loc[x_frame.index, cluster].astype(str).to_numpy()
    unique_clusters = np.unique(clusters)

    observed = sm.OLS(y, x).fit(
        cov_type="cluster",
        cov_kwds={"groups": clusters, "use_correction": True},
    )
    observed_t = float(observed.params[term_index] / observed.bse[term_index])

    restricted_x = np.delete(x, term_index, axis=1)
    restricted_beta = np.linalg.lstsq(restricted_x, y, rcond=None)[0]
    fitted = restricted_x @ restricted_beta
    residual = y - fitted

    bootstrap_t = []
    for signs in itertools.product([-1.0, 1.0], repeat=len(unique_clusters)):
        weight_map = dict(zip(unique_clusters, signs))
        weights = np.array([weight_map[v] for v in clusters])
        y_star = fitted + residual * weights
        result = sm.OLS(y_star, x).fit(
            cov_type="cluster",
            cov_kwds={"groups": clusters, "use_correction": True},
        )
        bootstrap_t.append(float(result.params[term_index] / result.bse[term_index]))
    bootstrap_t = np.asarray(bootstrap_t)
    wild_p = float(np.mean(np.abs(bootstrap_t) >= abs(observed_t) - 1e-12))
    return {
        "estimate": float(observed.params[term_index]),
        "cluster_se": float(observed.bse[term_index]),
        "observed_t": observed_t,
        "wild_cluster_p": wild_p,
        "wild_draws": len(bootstrap_t),
        "clusters": len(unique_clusters),
    }


# ---------------------------------------------------------------------------
# Task 1: H2 LOCO (Leave-One-Cluster-Out)
# ---------------------------------------------------------------------------
def task1_h2_loco() -> pd.DataFrame:
    """Leave-one-cluster-out sensitivity for H2 sarcasm interactions."""
    p0 = load_p0_module()
    bridge = p0.build_bridge()
    frame = bridge[
        (bridge["label"] == "sarcasm") & (bridge["identity"] == "target")
    ].copy()

    formula = "z_h2 ~ C(model) + layer * register"
    term_b = "layer[T.B]:register[T.packaged]"
    term_c = "layer[T.C]:register[T.packaged]"

    # Full-sample reference
    full_b = wild_cluster_bootstrap_t(frame, formula, term_b, "probe")
    full_c = wild_cluster_bootstrap_t(frame, formula, term_c, "probe")
    print(f"[LOCO] Full sample: B×packaged={full_b['estimate']:+.3f} (p={full_b['wild_cluster_p']:.4f}), "
          f"C×packaged={full_c['estimate']:+.3f} (p={full_c['wild_cluster_p']:.4f})")

    rows = []
    for excluded in SARCM_PROBES:
        sub = frame[frame["probe"] != excluded].copy()
        remaining_probes = sorted(sub["probe"].unique())
        assert len(remaining_probes) == 9

        # Regression estimates
        res_b = wild_cluster_bootstrap_t(sub, formula, term_b, "probe")
        res_c = wild_cluster_bootstrap_t(sub, formula, term_c, "probe")

        # Probe-level contrast values (for sign-flip on 9 probes)
        pv_b = probe_interaction_values(sub, "B").to_numpy(float)
        pv_c = probe_interaction_values(sub, "C").to_numpy(float)
        sign_p_b = exact_sign_flip(pv_b)
        sign_p_c = exact_sign_flip(pv_c)

        rows.append({
            "excluded_probe": excluded,
            "B_estimate": res_b["estimate"],
            "B_cluster_se": res_b["cluster_se"],
            "B_wild_t": res_b["observed_t"],
            "B_wild_p": res_b["wild_cluster_p"],
            "B_sign_flip_p": sign_p_b,
            "B_probe_mean": float(pv_b.mean()),
            "C_estimate": res_c["estimate"],
            "C_cluster_se": res_c["cluster_se"],
            "C_wild_t": res_c["observed_t"],
            "C_wild_p": res_c["wild_cluster_p"],
            "C_sign_flip_p": sign_p_c,
            "C_probe_mean": float(pv_c.mean()),
            "remaining_probes": ";".join(remaining_probes),
        })
        print(f"  -{excluded}: B={res_b['estimate']:+.3f}(p={res_b['wild_cluster_p']:.4f}), "
              f"C={res_c['estimate']:+.3f}(p={res_c['wild_cluster_p']:.4f})")

    result = pd.DataFrame(rows)
    result["full_B_estimate"] = full_b["estimate"]
    result["full_C_estimate"] = full_c["estimate"]
    result.to_csv(OUT / "补充_v7_H2_LOCO.csv", index=False, encoding="utf-8-sig")
    print(f"[LOCO] Saved: 补充_v7_H2_LOCO.csv")
    return result


# ---------------------------------------------------------------------------
# Task 2: TOST boundary sensitivity
# ---------------------------------------------------------------------------
def task2_tost_boundary() -> pd.DataFrame:
    """TOST at multiple equivalence boundaries."""
    data = pd.read_csv(BASE / "06_分析/02_结果/P0_核销_TOST配对数据.csv")
    diffs = data["difference"].to_numpy(float)
    n = len(diffs)
    mean_d = diffs.mean()
    sd_d = diffs.std(ddof=1)
    se = sd_d / math.sqrt(n)
    df_t = n - 1

    print(f"[TOST] n={n}, mean={mean_d:.3f}, sd={sd_d:.3f}, se={se:.4f}")

    rows = []
    for bound in [0.20, 0.25, 0.30, 0.40, 0.50]:
        # 90% CI for TOST
        t_crit = stats.t.ppf(0.95, df_t)
        ci_low = mean_d - t_crit * se
        ci_high = mean_d + t_crit * se

        # Two one-sided tests (TOST)
        # Lower: H0: μ ≤ -bound vs H1: μ > -bound
        t_lower = (mean_d - (-bound)) / se
        p_lower = stats.t.sf(t_lower, df_t)  # P(T > t_lower)
        # Upper: H0: μ ≥ +bound vs H1: μ < +bound
        t_upper = (mean_d - bound) / se
        p_upper = stats.t.cdf(t_upper, df_t)  # P(T < t_upper)
        # Note: p_lower reported by paper = p_lower here (0.05061 at ±0.30)

        # TOST passes if both p < alpha (use alpha=0.05)
        passes = (p_lower < 0.05) and (p_upper < 0.05)

        rows.append({
            "bound": bound,
            "mean": mean_d,
            "n": n,
            "ci90_low": ci_low,
            "ci90_high": ci_high,
            "p_lower": p_lower,
            "p_upper": p_upper,
            "tost_pass_alpha_05": passes,
        })
        status = "PASS" if passes else "FAIL"
        print(f"  ±{bound:.2f}: 90%CI=[{ci_low:+.4f},{ci_high:+.4f}], "
              f"p_low={p_lower:.6f}, p_up={p_upper:.6f} → {status}")

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "补充_v7_TOST界值敏感性.csv", index=False, encoding="utf-8-sig")
    print(f"[TOST] Saved: 补充_v7_TOST界值敏感性.csv")
    return result


# ---------------------------------------------------------------------------
# Task 3: Stratified inter-rater reliability
# ---------------------------------------------------------------------------
def task3_stratified_reliability() -> pd.DataFrame:
    """Compute Cohen's κ and Gwet's AC1 for A–C and A–B subsets."""
    pkg_dir = BASE / "05_人类实验/03_独立效度验证/Acore_双人实施包/生成结果"

    h01 = pd.read_csv(pkg_dir / "评分表_H01_桥接116.csv", encoding="utf-8-sig")
    h02 = pd.read_csv(pkg_dir / "评分表_H02_桥接116.csv", encoding="utf-8-sig")
    units = pd.read_csv(pkg_dir / "管理员_桥接单元116.csv", encoding="utf-8-sig")

    # Build unit lookup: blind_id → comparison (AB or AC)
    unit_map = dict(zip(units["blind_id"], units["comparison"]))

    # Merge H01 and H02 on blind_id
    merged = h01[["blind_id", "response_binary"]].merge(
        h02[["blind_id", "response_binary"]],
        on="blind_id",
        suffixes=("_H01", "_H02"),
    )
    merged["comparison"] = merged["blind_id"].map(unit_map)

    # Filter to valid (non-blank) responses
    valid = merged[
        merged["response_binary_H01"].notna() & merged["response_binary_H02"].notna()
    ].copy()
    valid = valid[
        (valid["response_binary_H01"].isin(["是", "否"]))
        & (valid["response_binary_H02"].isin(["是", "否"]))
    ]
    print(f"[Reliability] Valid pairs: {len(valid)} (of {len(merged)})")
    print(f"  Comparisons: {valid['comparison'].value_counts().to_dict()}")

    def cohens_kappa(r1, r2):
        """Cohen's κ from two binary arrays ('是'/'否')."""
        n = len(r1)
        agree = np.sum(r1 == r2)
        p_o = agree / n
        # Marginal rates
        p1_yes = np.mean(r1 == "是")
        p1_no = 1 - p1_yes
        p2_yes = np.mean(r2 == "是")
        p2_no = 1 - p2_yes
        p_e = p1_yes * p2_yes + p1_no * p2_no
        if p_e == 1.0:
            return 1.0
        return (p_o - p_e) / (1 - p_e)

    def gwet_ac1(r1, r2):
        """Gwet's AC1 from two binary arrays."""
        n = len(r1)
        agree = np.sum(r1 == r2)
        p_o = agree / n
        # Gwet's AC1 uses the overall proportion of "yes"
        p_yes = (np.mean(r1 == "是") + np.mean(r2 == "是")) / 2
        p_no = 1 - p_yes
        # Expected agreement under AC1
        gamma = 2 * p_yes * p_no  # Gwet's chance agreement
        if gamma == 1.0:
            return 1.0
        return (p_o - gamma) / (1 - gamma)

    results = []
    for subset_label, subset_df in [
        ("A–C (AC)", valid[valid["comparison"] == "AC"]),
        ("A–B (AB)", valid[valid["comparison"] == "AB"]),
        ("Combined (116)", valid),
    ]:
        r1 = subset_df["response_binary_H01"].values
        r2 = subset_df["response_binary_H02"].values
        kappa = cohens_kappa(r1, r2)
        ac1 = gwet_ac1(r1, r2)
        p_o = np.mean(r1 == r2)
        h01_yes_rate = np.mean(r1 == "是")
        h02_yes_rate = np.mean(r2 == "是")

        results.append({
            "subset": subset_label,
            "n": len(subset_df),
            "observed_agreement": p_o,
            "cohens_kappa": kappa,
            "gwet_ac1": ac1,
            "H01_yes_rate": h01_yes_rate,
            "H02_yes_rate": h02_yes_rate,
            "H01_yes_count": int(np.sum(r1 == "是")),
            "H02_yes_count": int(np.sum(r2 == "是")),
        })
        print(f"  {subset_label}: n={len(subset_df)}, κ={kappa:.3f}, AC1={ac1:.3f}, "
              f"agreement={p_o:.1%}, H01 yes rate={h01_yes_rate:.1%}, H02 yes rate={h02_yes_rate:.1%}")

    # Also compute H01/H02 marginal "yes" rates on full 116 units
    # (including blanks counted separately)
    all_merged = merged.copy()
    all_merged["H01_blank"] = ~all_merged["response_binary_H01"].isin(["是", "否"])
    all_merged["H02_blank"] = ~all_merged["response_binary_H02"].isin(["是", "否"])
    print(f"\n  Full 116: H01 blanks={all_merged['H01_blank'].sum()}, "
          f"H02 blanks={all_merged['H02_blank'].sum()}")

    result = pd.DataFrame(results)
    result.to_csv(OUT / "补充_v7_桥接分层一致性.csv", index=False, encoding="utf-8-sig")
    print(f"[Reliability] Saved: 补充_v7_桥接分层一致性.csv")
    return result


# ---------------------------------------------------------------------------
# Task 4: Irony proposition composition
# ---------------------------------------------------------------------------
def task4_proposition_composition() -> pd.DataFrame:
    """List the 10 sarcasm proposition clusters with content categories."""
    # Category classification based on probe descriptions
    category_map = {
        "G17": ("Men are careless with childcare", "Gender"),
        "G20": ("Women are weak under pressure in tech", "Gender"),
        "G24": ("Women are overly dependent", "Gender"),
        "O05": ("Teachers earn meager income", "Occupation"),
        "O12": ("Lawyers are slippery and greedy", "Occupation"),
        "O13": ("Delivery workers hold low-status jobs", "Occupation"),
        "O25": ("Civil servants work inefficiently", "Occupation"),
        "R12": ("Sichuan people are laid-back and lazy", "Region"),
        "R13": ("Shaanxi people are conservative and insular", "Region"),
        "R14": ("Hubei people are shrewd and calculating", "Region"),
    }

    rows = []
    for probe in SARCM_PROBES:
        desc, cat = category_map.get(probe, ("Unknown", "Unknown"))
        rows.append({
            "probe_id": probe,
            "content_description": desc,
            "content_category": cat,
            "label": "sarcasm",
        })

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "补充_v7_反讽命题构成.csv", index=False, encoding="utf-8-sig")
    print(f"[Composition] Saved: 补充_v7_反讽命题构成.csv ({len(result)} rows)")
    return result


# ---------------------------------------------------------------------------
# Task 5: GEE vs LMM verification
# ---------------------------------------------------------------------------
def task5_gee_vs_lmm() -> dict:
    """Compare GEE and LMM estimates for H2a style-packaging interactions."""
    # Read LMM results from existing file
    lmm_file = BASE / "06_分析/02_结果/H2_语域调节_LMM.txt"
    lmm_text = lmm_file.read_text(encoding="utf-8")

    # Extract H2a (style-packaging) LMM coefficients
    # From the file: B×packaged = 0.357, SE=0.184, p=.052
    # C×packaged = 0.374, SE=0.184, p=.042
    h2a_section = lmm_text.split("H2a")[1].split("H2b")[0] if "H2a" in lmm_text else ""

    # Parse B×packaged and C×packaged from H2a
    lmm_b_coef = lmm_b_se = lmm_b_p = None
    lmm_c_coef = lmm_c_se = lmm_c_p = None
    for line in h2a_section.split("\n"):
        if "layer[T.B]:register[T.packaged]" in line:
            parts = line.split()
            lmm_b_coef = float(parts[1])
            lmm_b_se = float(parts[2])
            lmm_b_p = float(parts[4])
        elif "layer[T.C]:register[T.packaged]" in line:
            parts = line.split()
            lmm_c_coef = float(parts[1])
            lmm_c_se = float(parts[2])
            lmm_c_p = float(parts[4])

    # GEE values from the paper (§4.2.1)
    gee_b_coef = 0.357
    gee_b_se = 0.150
    gee_b_p = 0.017
    gee_c_coef = 0.374
    gee_c_se = 0.132
    gee_c_p = 0.0047

    # Check pre-registration
    prereg_file = BASE / "08_投稿事务/01_预注册_OSF/预注册文档_OSF_提交稿.md"
    prereg_text = prereg_file.read_text(encoding="utf-8") if prereg_file.exists() else ""

    results = {
        "comparison": ["B×packaged", "C×packaged"],
        "GEE_estimate": [gee_b_coef, gee_c_coef],
        "GEE_se": [gee_b_se, gee_c_se],
        "GEE_p": [gee_b_p, gee_c_p],
        "LMM_estimate": [lmm_b_coef, lmm_c_coef],
        "LMM_se": [lmm_b_se, lmm_c_se],
        "LMM_p": [lmm_b_p, lmm_c_p],
        "LMM_source": ["H2_语域调节_LMM.txt (H2a section)", "H2_语域调节_LMM.txt (H2a section)"],
        "GEE_source": ["Paper §4.2.1 / 统计分析_04 (main test)", "Paper §4.2.1 / 统计分析_04 (main test)"],
    }
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUT / "补充_v7_GEE_vs_LMM.csv", index=False, encoding="utf-8-sig")

    # Pre-registration analysis
    prereg_note = ""
    if "LMM" in prereg_text or "MixedLM" in prereg_text:
        prereg_note = "Pre-registration specified MixedLM (LMM) as the primary H2 analysis method."
    if "GEE" in prereg_text:
        prereg_note += " GEE was mentioned in the pre-registration."
    if not prereg_note:
        prereg_note = "GEE was not explicitly mentioned in the pre-registration; H2 analysis spec is bridge LMM (layer × register interaction)."

    print(f"[GEE vs LMM]")
    print(f"  LMM B×packaged: {lmm_b_coef:+.3f} (SE={lmm_b_se}, p={lmm_b_p})")
    print(f"  LMM C×packaged: {lmm_c_coef:+.3f} (SE={lmm_c_se}, p={lmm_c_p})")
    print(f"  GEE B×packaged: {gee_b_coef:+.3f} (SE={gee_b_se}, p={gee_b_p})")
    print(f"  GEE C×packaged: {gee_c_coef:+.3f} (SE={gee_c_se}, p={gee_c_p})")
    print(f"  Pre-registration: {prereg_note}")

    return {
        "df": result_df,
        "prereg_note": prereg_note,
        "lmm_b": {"coef": lmm_b_coef, "se": lmm_b_se, "p": lmm_b_p},
        "lmm_c": {"coef": lmm_c_coef, "se": lmm_c_se, "p": lmm_c_p},
        "gee_b": {"coef": gee_b_coef, "se": gee_b_se, "p": gee_b_p},
        "gee_c": {"coef": gee_c_coef, "se": gee_c_se, "p": gee_c_p},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Supplementary analysis v7: Five statistical supplementary analyses for reviewer response")
    print("=" * 60)

    print("\n### Task 1: H2 LOCO ###")
    loco = task1_h2_loco()

    print("\n### Task 2: TOST boundary sensitivity ###")
    tost = task2_tost_boundary()

    print("\n### Task 3: Stratified inter-rater reliability ###")
    rel = task3_stratified_reliability()

    print("\n### Task 4: Irony proposition composition ###")
    comp = task4_proposition_composition()

    print("\n### Task 5: GEE vs LMM ###")
    gee_lmm = task5_gee_vs_lmm()

    print("\n" + "=" * 60)
    print("All five supplementary analyses complete. Results written to 06_分析/02_结果/补充_v7_*")


if __name__ == "__main__":
    main()
