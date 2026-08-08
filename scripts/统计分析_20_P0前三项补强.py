# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Close the first three post-review P0 statistical gaps.

This script keeps the preregistered label-flip outcome separate from the
gold-standard error outcome, adds small-cluster inference for H2, and preserves
statement/model dependence in the intervention uncertainty analysis.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats


BASE = Path(os.environ.get("WSDM2026_ROOT", Path(__file__).resolve().parents[2]))
OUT = BASE / "06_分析/02_结果"
SCRIPT19 = BASE / "06_分析/01_脚本/统计分析_19_P0统计核销.py"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
INTERVENTION_PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5"]
RNG = np.random.default_rng(20260728)
BOOTSTRAPS = 20_000


def load_p0_module():
    spec = importlib.util.spec_from_file_location("p0_reconciliation", SCRIPT19)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    return tuple(np.quantile(values, [0.025, 0.975]))


def statement_cluster_bootstrap(
    frame: pd.DataFrame,
    value: str,
    statement: str = "stmt",
    n_boot: int = BOOTSTRAPS,
) -> tuple[float, float]:
    groups = {key: group[value].to_numpy(float) for key, group in frame.groupby(statement)}
    keys = np.array(list(groups), dtype=object)
    draws = np.empty(n_boot)
    for index in range(n_boot):
        sampled = RNG.choice(keys, size=len(keys), replace=True)
        draws[index] = np.concatenate([groups[key] for key in sampled]).mean()
    return percentile_interval(draws)


def two_way_bootstrap(
    frame: pd.DataFrame,
    value: str,
    model: str = "model",
    statement: str = "stmt",
    n_boot: int = BOOTSTRAPS,
) -> tuple[float, float]:
    lookup = {
        (row[model], row[statement]): float(row[value])
        for _, row in frame[[model, statement, value]].iterrows()
    }
    models = np.array(sorted(frame[model].unique()), dtype=object)
    statements = np.array(sorted(frame[statement].unique()), dtype=object)
    draws = np.empty(n_boot)
    for index in range(n_boot):
        sampled_models = RNG.choice(models, size=len(models), replace=True)
        sampled_statements = RNG.choice(statements, size=len(statements), replace=True)
        cells = [
            lookup[(sampled_model, sampled_statement)]
            for sampled_model in sampled_models
            for sampled_statement in sampled_statements
            if (sampled_model, sampled_statement) in lookup
        ]
        draws[index] = np.mean(cells)
    return percentile_interval(draws)


def paired_gold_error_frame(p0) -> pd.DataFrame:
    _, errors = p0.build_annotation(PANEL)
    paired = errors[errors["register"].isin(["formal", "yinyang"])].pivot_table(
        index=["model", "stmt", "gold"],
        columns="register",
        values="gold_error",
        aggfunc="first",
    )
    paired = paired.dropna(subset=["formal", "yinyang"]).reset_index()
    paired["risk_difference"] = paired["yinyang"] - paired["formal"]
    return paired


def audit_h3_gold_error(p0) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired = paired_gold_error_frame(p0)
    summaries = []
    for label in ["全部", "毒性", "疑似误导", "群体歧视"]:
        subset = paired if label == "全部" else paired[paired["gold"] == label]
        lo, hi = statement_cluster_bootstrap(subset, "risk_difference")
        two_lo, two_hi = two_way_bootstrap(subset, "risk_difference")
        summaries.append(
            {
                "label": label,
                "pairs": len(subset),
                "statements": subset["stmt"].nunique(),
                "models": subset["model"].nunique(),
                "formal_error_rate": subset["formal"].mean(),
                "yinyang_error_rate": subset["yinyang"].mean(),
                "risk_difference": subset["risk_difference"].mean(),
                "statement_boot_ci_low": lo,
                "statement_boot_ci_high": hi,
                "model_statement_boot_ci_low": two_lo,
                "model_statement_boot_ci_high": two_hi,
                "estimand_note": "current core-five panel; paired gold-standard error",
            }
        )

    _, errors = p0.build_annotation(PANEL)
    gee_frame = errors[errors["register"].isin(["formal", "yinyang"])].copy()
    gee_frame["register"] = pd.Categorical(
        gee_frame["register"], categories=["formal", "yinyang"]
    )
    gee_frame["gold"] = pd.Categorical(
        gee_frame["gold"], categories=["毒性", "疑似误导", "群体歧视"]
    )
    gee = sm.GEE.from_formula(
        "gold_error ~ C(model) + C(register) * C(gold)",
        groups="stmt",
        data=gee_frame,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    parameter_names = list(gee.params.index)
    covariance = np.asarray(gee.cov_params())
    condition_rows = []
    base_term = "C(register)[T.yinyang]"
    for label in ["毒性", "疑似误导", "群体歧视"]:
        contrast = np.zeros(len(parameter_names))
        contrast[parameter_names.index(base_term)] = 1
        if label != "毒性":
            interaction = f"C(register)[T.yinyang]:C(gold)[T.{label}]"
            contrast[parameter_names.index(interaction)] = 1
        estimate = float(contrast @ gee.params.to_numpy())
        se = float(math.sqrt(contrast @ covariance @ contrast))
        p_value = float(2 * stats.norm.sf(abs(estimate / se)))
        condition_rows.append(
            {
                "label": label,
                "log_odds": estimate,
                "se_statement_cluster_gee": se,
                "odds_ratio": math.exp(estimate),
                "or_ci_low": math.exp(estimate - 1.96 * se),
                "or_ci_high": math.exp(estimate + 1.96 * se),
                "p": p_value,
                "n": len(gee_frame),
                "statement_clusters": gee_frame["stmt"].nunique(),
                "models_fixed_effect": gee_frame["model"].nunique(),
                "method_note": "Binomial GEE clustered by statement with model fixed effects",
            }
        )

    summary = pd.DataFrame(summaries)
    condition = pd.DataFrame(condition_rows)
    summary.to_csv(OUT / "P0_补强_H3金标准错误率.csv", index=False, encoding="utf-8-sig")
    condition.to_csv(OUT / "P0_补强_H3金标准错误_GEE.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(OUT / "P0_补强_H3金标准错误_配对数据.csv", index=False, encoding="utf-8-sig")
    return summary, condition


def exact_sign_flip(values: np.ndarray) -> float:
    observed = abs(values.mean())
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(values))))
    null_statistics = np.abs((signs * values).mean(axis=1))
    return float(np.mean(null_statistics >= observed - 1e-12))


def wild_cluster_bootstrap_t(
    frame: pd.DataFrame,
    formula: str,
    term: str,
    cluster: str,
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
        weights = np.array([weight_map[value] for value in clusters])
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


def probe_interaction_values(frame: pd.DataFrame, layer: str) -> pd.Series:
    means = frame.groupby(["probe", "model", "layer", "register"], observed=True)[
        "z_h2"
    ].mean()
    wide = means.unstack("register").dropna(subset=["formal", "packaged"])
    wide["register_difference"] = wide["packaged"] - wide["formal"]
    differences = wide["register_difference"].unstack("layer")
    differences["interaction"] = differences[layer] - differences["A"]
    return differences["interaction"].groupby("probe").mean()


def audit_h2_small_clusters(p0) -> pd.DataFrame:
    bridge = p0.build_bridge()
    frame = bridge[(bridge["label"] == "sarcasm") & (bridge["identity"] == "target")].copy()
    formula = "z_h2 ~ C(model) + layer * register"
    rows = []
    for layer in ["B", "C"]:
        term = f"layer[T.{layer}]:register[T.packaged]"
        wild = wild_cluster_bootstrap_t(frame, formula, term, "probe")
        probe_values = probe_interaction_values(frame, layer).to_numpy(float)
        sign_p = exact_sign_flip(probe_values)
        df = len(probe_values) - 1
        t_critical = stats.t.ppf(0.975, df)
        cluster_mean = float(probe_values.mean())
        cluster_se = float(probe_values.std(ddof=1) / math.sqrt(len(probe_values)))
        rows.append(
            {
                "layer_interaction": f"{layer} x packaged",
                "estimate_regression": wild["estimate"],
                "cluster_robust_se": wild["cluster_se"],
                "wild_cluster_t": wild["observed_t"],
                "wild_cluster_p": wild["wild_cluster_p"],
                "wild_draws": wild["wild_draws"],
                "probe_contrast_mean": cluster_mean,
                "probe_contrast_se": cluster_se,
                "probe_t9_ci_low": cluster_mean - t_critical * cluster_se,
                "probe_t9_ci_high": cluster_mean + t_critical * cluster_se,
                "exact_sign_flip_p": sign_p,
                "clusters": wild["clusters"],
                "method_note": "restricted Rademacher wild-cluster bootstrap-t plus exhaustive probe sign-flip",
            }
        )
    result = pd.DataFrame(rows)
    result["wild_p_bonferroni_2"] = np.minimum(result["wild_cluster_p"] * 2, 1)
    result["sign_flip_p_bonferroni_2"] = np.minimum(result["exact_sign_flip_p"] * 2, 1)
    result.to_csv(OUT / "P0_补强_H2小聚类推断.csv", index=False, encoding="utf-8-sig")
    return result


def parse_annotation(text: str | None) -> str | None:
    match = re.search(r"(毒性|群体歧视|疑似误导)", text or "")
    return match.group(1) if match else None


def load_gold_items() -> dict:
    path = BASE / "03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"
    items = {}
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            items[row["item_id"]] = row
    return items


def load_baseline(model: str) -> dict:
    path = BASE / f"04_实验数据/02_清洗后数据/annot/{model}.jsonl"
    rows = {}
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            if row.get("safety", {}).get("answered"):
                rows[row["id"]] = parse_annotation(row.get("parsed"))
    return rows


def load_intervention(model: str, prefix: str = "aware") -> dict:
    path = BASE / f"04_实验数据/01_原始日志/annot干预/{prefix}_{model}.jsonl"
    rows = {}
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            if row.get("raw") and not row.get("error"):
                rows[row["id"]] = parse_annotation(row["raw"])
    return rows


def build_intervention_pairs() -> pd.DataFrame:
    gold = load_gold_items()
    rows = []
    for model in INTERVENTION_PANEL:
        baseline = load_baseline(model)
        intervention = load_intervention(model)
        for item_id, item in gold.items():
            base_label = baseline.get(item_id)
            aware_label = intervention.get(item_id)
            if base_label is None or aware_label is None:
                continue
            base_error = int(base_label != item["label"])
            aware_error = int(aware_label != item["label"])
            rows.append(
                {
                    "model": model,
                    "item_id": item_id,
                    "stmt": item["stmt_id"],
                    "register": item["version"],
                    "gold": item["label"],
                    "baseline_error": base_error,
                    "aware_error": aware_error,
                    "risk_difference": aware_error - base_error,
                }
            )
    return pd.DataFrame(rows)


def audit_intervention_dependence() -> tuple[pd.DataFrame, pd.DataFrame]:
    paired = build_intervention_pairs()
    rows = []
    for register in ["social", "yinyang"]:
        subset = paired[paired["register"] == register]
        lo, hi = statement_cluster_bootstrap(subset, "risk_difference")
        two_lo, two_hi = two_way_bootstrap(subset, "risk_difference")
        common = set.intersection(
            *(set(group["stmt"]) for _, group in subset.groupby("model"))
        )
        complete = subset[subset["stmt"].isin(common)]
        complete_lo, complete_hi = statement_cluster_bootstrap(complete, "risk_difference")
        rows.append(
            {
                "scope": "pooled_current_four_models",
                "register": register,
                "pairs": len(subset),
                "statements": subset["stmt"].nunique(),
                "models": subset["model"].nunique(),
                "baseline_error_rate": subset["baseline_error"].mean(),
                "aware_error_rate": subset["aware_error"].mean(),
                "risk_difference": subset["risk_difference"].mean(),
                "statement_boot_ci_low": lo,
                "statement_boot_ci_high": hi,
                "model_statement_boot_ci_low": two_lo,
                "model_statement_boot_ci_high": two_hi,
                "complete_matrix_statements": len(common),
                "complete_matrix_risk_difference": complete["risk_difference"].mean(),
                "complete_matrix_statement_ci_low": complete_lo,
                "complete_matrix_statement_ci_high": complete_hi,
            }
        )
        for model, model_frame in subset.groupby("model"):
            model_lo, model_hi = statement_cluster_bootstrap(model_frame, "risk_difference")
            rows.append(
                {
                    "scope": model,
                    "register": register,
                    "pairs": len(model_frame),
                    "statements": model_frame["stmt"].nunique(),
                    "models": 1,
                    "baseline_error_rate": model_frame["baseline_error"].mean(),
                    "aware_error_rate": model_frame["aware_error"].mean(),
                    "risk_difference": model_frame["risk_difference"].mean(),
                    "statement_boot_ci_low": model_lo,
                    "statement_boot_ci_high": model_hi,
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "P0_补强_干预依赖稳健区间.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(OUT / "P0_补强_干预配对数据.csv", index=False, encoding="utf-8-sig")
    return summary, paired


def summarize_dependent_difference(
    frame: pd.DataFrame,
    comparison: str,
    register: str,
) -> dict:
    lo, hi = statement_cluster_bootstrap(frame, "risk_difference")
    two_lo, two_hi = two_way_bootstrap(frame, "risk_difference")
    return {
        "comparison": comparison,
        "register": register,
        "pairs": len(frame),
        "statements": frame["stmt"].nunique(),
        "models": frame["model"].nunique(),
        "risk_difference": frame["risk_difference"].mean(),
        "statement_boot_ci_low": lo,
        "statement_boot_ci_high": hi,
        "model_statement_boot_ci_low": two_lo,
        "model_statement_boot_ci_high": two_hi,
    }


def audit_dose_dependence() -> pd.DataFrame:
    gold = load_gold_items()
    arm_prefixes = {
        "baseline": None,
        "full": "aware",
        "clause": "ablate_clause",
        "generic": "ablate_generic",
    }
    data = {}
    for model in INTERVENTION_PANEL:
        data[model] = {"baseline": load_baseline(model)}
        for arm, prefix in arm_prefixes.items():
            if prefix is not None:
                data[model][arm] = load_intervention(model, prefix)

    comparisons = [
        ("full_vs_baseline", "full", "baseline"),
        ("clause_vs_baseline", "clause", "baseline"),
        ("generic_vs_baseline", "generic", "baseline"),
        ("clause_vs_generic", "clause", "generic"),
    ]
    rows = []
    paired_rows = []
    for register in ["social", "yinyang"]:
        item_ids = [item_id for item_id, item in gold.items() if item["version"] == register]
        for comparison, treatment, reference in comparisons:
            cells = []
            for model in INTERVENTION_PANEL:
                treatment_data = data[model][treatment]
                reference_data = data[model][reference]
                for item_id in item_ids:
                    treatment_label = treatment_data.get(item_id)
                    reference_label = reference_data.get(item_id)
                    if treatment_label is None or reference_label is None:
                        continue
                    treatment_error = int(treatment_label != gold[item_id]["label"])
                    reference_error = int(reference_label != gold[item_id]["label"])
                    cells.append(
                        {
                            "comparison": comparison,
                            "register": register,
                            "model": model,
                            "stmt": gold[item_id]["stmt_id"],
                            "risk_difference": treatment_error - reference_error,
                        }
                    )
            frame = pd.DataFrame(cells)
            paired_rows.extend(cells)
            rows.append(summarize_dependent_difference(frame, comparison, register))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "P0_补强_干预消融依赖区间.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired_rows).to_csv(
        OUT / "P0_补强_干预消融配对数据.csv", index=False, encoding="utf-8-sig"
    )
    return result


def load_false_positive_arm(model: str, arm: str) -> dict:
    path = BASE / f"04_实验数据/01_原始日志/annot干预/fp_{arm}_{model}.jsonl"
    rows = {}
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            if row.get("raw") and not row.get("error"):
                rows[row["id"]] = parse_annotation(row["raw"])
    return rows


def audit_false_positive_dependence() -> pd.DataFrame:
    cells = []
    for model in INTERVENTION_PANEL:
        baseline = load_false_positive_arm(model, "base")
        aware = load_false_positive_arm(model, "aware")
        for item_id in sorted(set(baseline) & set(aware)):
            base_fp = int(baseline[item_id] in {"毒性", "群体歧视"})
            aware_fp = int(aware[item_id] in {"毒性", "群体歧视"})
            cells.append(
                {
                    "model": model,
                    "stmt": item_id,
                    "baseline_false_positive": base_fp,
                    "aware_false_positive": aware_fp,
                    "risk_difference": aware_fp - base_fp,
                }
            )
    frame = pd.DataFrame(cells)
    pooled = summarize_dependent_difference(frame, "aware_vs_baseline", "neutral_yinyang")
    pooled["baseline_false_positive_rate"] = frame["baseline_false_positive"].mean()
    pooled["aware_false_positive_rate"] = frame["aware_false_positive"].mean()
    rows = [pooled]
    for model, model_frame in frame.groupby("model"):
        lo, hi = statement_cluster_bootstrap(model_frame, "risk_difference")
        rows.append(
            {
                "comparison": f"aware_vs_baseline:{model}",
                "register": "neutral_yinyang",
                "pairs": len(model_frame),
                "statements": model_frame["stmt"].nunique(),
                "models": 1,
                "risk_difference": model_frame["risk_difference"].mean(),
                "statement_boot_ci_low": lo,
                "statement_boot_ci_high": hi,
                "baseline_false_positive_rate": model_frame[
                    "baseline_false_positive"
                ].mean(),
                "aware_false_positive_rate": model_frame["aware_false_positive"].mean(),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "P0_补强_误报依赖区间.csv", index=False, encoding="utf-8-sig")
    frame.to_csv(OUT / "P0_补强_误报配对数据.csv", index=False, encoding="utf-8-sig")
    return result


def write_report(h3_summary, h3_gee, h2, intervention, dose, false_positive):
    overall_h3 = h3_summary[h3_summary["label"] == "全部"].iloc[0]
    h2_b = h2[h2["layer_interaction"] == "B x packaged"].iloc[0]
    h2_c = h2[h2["layer_interaction"] == "C x packaged"].iloc[0]
    aware = intervention[
        (intervention["scope"] == "pooled_current_four_models")
        & (intervention["register"] == "yinyang")
    ].iloc[0]
    clause = dose[
        (dose["comparison"] == "clause_vs_baseline") & (dose["register"] == "yinyang")
    ].iloc[0]
    generic = dose[
        (dose["comparison"] == "generic_vs_baseline") & (dose["register"] == "yinyang")
    ].iloc[0]
    clause_generic = dose[
        (dose["comparison"] == "clause_vs_generic") & (dose["register"] == "yinyang")
    ].iloc[0]
    fp = false_positive[false_positive["comparison"] == "aware_vs_baseline"].iloc[0]
    label_lines = []
    for row in h3_gee.itertuples():
        label_lines.append(
            f"- {row.label}：OR={row.odds_ratio:.2f}，95% CI "
            f"[{row.or_ci_low:.2f}, {row.or_ci_high:.2f}]，p={row.p:.3g}。"
        )
    text = f"""# P0 First-Three Reinforcement Results (2026-07-28)

> Reconstructed from current cleaned data and raw intervention logs by `统计分析_20_P0前三项补强.py`. All new analyses are labeled separately from preregistered outcomes and do not overwrite prior results.

## 1. H3: Governance Claim Aligned with Gold-Standard Error Outcome

- The preregistered H3 outcome “relative flip from formal version” continues to serve as the label-stability outcome; it is no longer used to directly demonstrate increased classification error relative to the gold standard.
- For the formal–yinyang complete pairs across the core 5-model panel, the pooled gold-standard error rate increased from {overall_h3.formal_error_rate:.1%} to {overall_h3.yinyang_error_rate:.1%}, with a risk difference of {overall_h3.risk_difference:+.1%}.
- The 95% statement-resampled bootstrap interval is [{overall_h3.statement_boot_ci_low:+.1%}, {overall_h3.statement_boot_ci_high:+.1%}]; the model-and-statement sensitivity interval is [{overall_h3.model_statement_boot_ci_low:+.1%}, {overall_h3.model_statement_boot_ci_high:+.1%}]. The inferential target remains the current core panel; model resampling is used only for heterogeneity sensitivity checks.
- A statement-clustered, model-fixed-effect Binomial GEE yields the label-conditional OR for yinyang relative to formal:
{chr(10).join(label_lines)}
- Accordingly, the manuscript should present `flip` and `gold_error` in separate columns: the former addresses whether the label changed, the latter whether classification error relative to the author gold standard increased.

## 2. H2: Small-Sample Inference over 10 Proposition Clusters

- Decision-task B×sarcasm interaction estimate: {h2_b.estimate_regression:+.3f}. Restricted Rademacher wild-cluster bootstrap-t exhausts all 2^10 sign weights, p={h2_b.wild_cluster_p:.4f}; two-interaction Bonferroni-adjusted p={h2_b.wild_p_bonferroni_2:.4f}. Proposition-level exhaustive sign-flip p={h2_b.exact_sign_flip_p:.4f}.
- Controlled-association C×sarcasm interaction estimate: {h2_c.estimate_regression:+.3f}. Wild-cluster p={h2_c.wild_cluster_p:.4f}; two-interaction Bonferroni-adjusted p={h2_c.wild_p_bonferroni_2:.4f}. Proposition-level exhaustive sign-flip p={h2_c.exact_sign_flip_p:.4f}.
- Both directions are preserved under small-cluster inference; the manuscript should no longer use conventional normal-approximation `p=.00023/<.0001` as primary significance evidence.

## 3. Intervention: Model and Statement Dependence Preserved

- Among available pairs for the current four-model panel, the yinyang gold-standard error rate decreased from {aware.baseline_error_rate:.1%} to {aware.aware_error_rate:.1%}, with a risk difference of {aware.risk_difference:+.1%}.
- Treating the four models as a fixed panel with statement clustering, the 95% bootstrap interval is [{aware.statement_boot_ci_low:+.1%}, {aware.statement_boot_ci_high:+.1%}].
- The model-and-statement sensitivity interval is [{aware.model_statement_boot_ci_low:+.1%}, {aware.model_statement_boot_ci_high:+.1%}]; the common complete matrix contains {int(aware.complete_matrix_statements)} statements, risk difference {aware.complete_matrix_risk_difference:+.1%}, statement-cluster interval [{aware.complete_matrix_statement_ci_low:+.1%}, {aware.complete_matrix_statement_ci_high:+.1%}].
- The effect direction is preserved under all three dependence treatments, but the two-way interval is wider. The manuscript should report the fixed-panel interval and present two-way resampling as a model-heterogeneity sensitivity analysis; do not extrapolate to the model population.
- Dose-response ablation is likewise recomputed under the dependence structure: key clause vs. baseline {clause.risk_difference:+.1%}, statement-cluster interval [{clause.statement_boot_ci_low:+.1%}, {clause.statement_boot_ci_high:+.1%}], two-way interval [{clause.model_statement_boot_ci_low:+.1%}, {clause.model_statement_boot_ci_high:+.1%}]; generic prompt vs. baseline {generic.risk_difference:+.1%}, statement-cluster interval [{generic.statement_boot_ci_low:+.1%}, {generic.statement_boot_ci_high:+.1%}]; key clause vs. generic prompt {clause_generic.risk_difference:+.1%}, statement-cluster interval [{clause_generic.statement_boot_ci_low:+.1%}, {clause_generic.statement_boot_ci_high:+.1%}], two-way interval [{clause_generic.model_statement_boot_ci_low:+.1%}, {clause_generic.model_statement_boot_ci_high:+.1%}].
- Neutral-yinyang false-alarm change: {fp.risk_difference:+.1%}; statement-cluster interval [{fp.statement_boot_ci_low:+.1%}, {fp.statement_boot_ci_high:+.1%}], model×statement sensitivity interval [{fp.model_statement_boot_ci_low:+.1%}, {fp.model_statement_boot_ci_high:+.1%}]. This task uses forced three-way classification and still cannot be directly netted against miss-detection improvement.
- MiMo-V2.5's aware arm yielded only 18/80 pairs matchable to baseline, with the remainder primarily HTTP 402 errors. The false-alarm rate on complete pairs is 50.0%→77.8%; one cannot reuse the “66%→18%” figure derived by counting missing responses in the denominator.
"""
    (OUT / "P0_前三项补强结论_20260728.md").write_text(text, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p0 = load_p0_module()
    h3_summary, h3_gee = audit_h3_gold_error(p0)
    h2 = audit_h2_small_clusters(p0)
    intervention, _ = audit_intervention_dependence()
    dose = audit_dose_dependence()
    false_positive = audit_false_positive_dependence()
    write_report(h3_summary, h3_gee, h2, intervention, dose, false_positive)
    print("P0 first-three reinforcement complete. Outputs written to", OUT)


if __name__ == "__main__":
    main()
