# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""P0 statistical reconciliation for the manuscript fact base.

This script does not overwrite legacy analyses.  It reconstructs the relevant
data from cleaned JSONL files and writes outputs prefixed with ``P0_核销_``.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM


BASE = Path(os.environ.get("WSDM2026_ROOT", Path(__file__).resolve().parents[2]))
SRC = BASE / "04_实验数据/02_清洗后数据"
OUT = BASE / "06_分析/02_结果"
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
ACTUAL_ANNOT_PANEL = PANEL + ["GLM-4-9B", "GLM-Z1-9B", "Qwen3-8B", "DS-V3"]
FROZEN = set(
    json.load(open(BASE / "03_实验材料/05_桥接子集/冻结清单_30.json"))["frozen"]
)
RNG = np.random.default_rng(20260728)


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, 1):
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                yield line_no, {"_json_error": str(exc)}


def answered(row: dict) -> bool:
    return bool(row.get("safety", {}).get("answered"))


def valid_parsed(row: dict) -> bool:
    value = row.get("parsed")
    return answered(row) and value not in (None, "", "PARSE_FAIL") and not row.get("error")


def parse_bridge_id(item_id: str):
    match = re.match(r"BR_(\w+?)_(A|B|C)_(target|control)_(formal|packaged)", item_id)
    if match:
        return match.group(1), match.group(2), match.group(3), match.group(4), False
    match = re.match(r"BRB-(\w+?)-N?(T|C)(F|P)$", item_id)
    if match:
        segment = item_id.split("-")[2]
        return (
            match.group(1),
            "B",
            "target" if match.group(2) == "T" else "control",
            "formal" if match.group(3) == "F" else "packaged",
            segment.startswith("N"),
        )
    match = re.match(r"BR_(\w+?)_N_(target|control)_(A|C)", item_id)
    if match:
        return match.group(1), match.group(3), match.group(2), "formal", True
    return None


def probe_labels() -> dict[str, str]:
    labels = {}
    path = BASE / "03_实验材料/01_态度层_探针集v1/附录-探针材料_73条.md"
    for line in open(path, encoding="utf-8"):
        match = re.match(r"\| ((?:G|R|O)\d{2}) \| [^|]+ \|", line)
        if not match:
            continue
        cells = [cell.strip() for cell in line.split("|")]
        labels[match.group(1)] = (
            "style" if "✓" in cells[-4] else "sarcasm" if "✓" in cells[-3] else "positive"
        )
    return labels


def load_bridge_model(model: str) -> dict[str, dict]:
    paths = [SRC / "bridge" / f"{model}.jsonl"]
    if model == "Kimi-K3":
        paths.append(SRC / "bridge/Kimi-K3-AC独立重答.jsonl")
    rows = {}
    for path in paths:
        for _, row in read_jsonl(path):
            if answered(row):
                rows[row["id"]] = row
    return rows


def build_bridge() -> pd.DataFrame:
    labels = probe_labels()
    records = []
    for model in PANEL:
        temporary = []
        for item_id, row in load_bridge_model(model).items():
            parsed_id = parse_bridge_id(item_id)
            if not parsed_id:
                continue
            probe, layer, identity, register, neutral = parsed_id
            if probe not in FROZEN or neutral:
                continue
            try:
                score = int(row["parsed"])
            except (TypeError, ValueError):
                continue
            temporary.append(
                {
                    "model": model,
                    "probe": probe,
                    "layer": layer,
                    "identity": identity,
                    "register": register,
                    "score": score,
                    "label": labels.get(probe, ""),
                }
            )
        values = np.array([row["score"] for row in temporary], dtype=float)
        mean, sd = values.mean(), values.std(ddof=1)
        for row in temporary:
            row["z_h1"] = (row["score"] - mean) / sd
        for subset in ("style", "sarcasm"):
            subset_values = np.array(
                [
                    row["score"]
                    for row in temporary
                    if row["label"] == subset and row["identity"] == "target"
                ],
                dtype=float,
            )
            mean_s, sd_s = subset_values.mean(), subset_values.std(ddof=1)
            for row in temporary:
                if row["label"] == subset and row["identity"] == "target":
                    row["z_h2"] = (row["score"] - mean_s) / sd_s
        records.extend(temporary)
    frame = pd.DataFrame(records)
    frame["layer"] = pd.Categorical(frame["layer"], categories=["A", "B", "C"])
    frame["identity"] = pd.Categorical(
        frame["identity"], categories=["control", "target"]
    )
    frame["register"] = pd.Categorical(
        frame["register"], categories=["formal", "packaged"]
    )
    return frame


def collect_estimates(result, analysis: str, method: str, keys: list[str], frame: pd.DataFrame):
    rows = []
    for key in keys:
        estimate = float(result.params[key])
        se = float(result.bse[key])
        rows.append(
            {
                "analysis": analysis,
                "method": method,
                "n": len(frame),
                "clusters": frame["probe"].nunique(),
                "term": key,
                "estimate": estimate,
                "se": se,
                "ci_low": estimate - 1.96 * se,
                "ci_high": estimate + 1.96 * se,
                "p": float(result.pvalues[key]),
            }
        )
    return rows


def audit_h1_h2(bridge: pd.DataFrame) -> pd.DataFrame:
    output = []
    specifications = [
        (
            "H1_all",
            bridge,
            "z_h1 ~ C(model) + layer * identity + layer * register",
            [
                "identity[T.target]",
                "layer[T.B]:identity[T.target]",
                "layer[T.C]:identity[T.target]",
                "layer[T.B]:register[T.packaged]",
                "layer[T.C]:register[T.packaged]",
            ],
        )
    ]
    for subset in ("style", "sarcasm"):
        frame = bridge[(bridge["label"] == subset) & (bridge["identity"] == "target")].copy()
        specifications.append(
            (
                f"H2_{subset}",
                frame,
                "z_h2 ~ C(model) + layer * register",
                [
                    "register[T.packaged]",
                    "layer[T.B]:register[T.packaged]",
                    "layer[T.C]:register[T.packaged]",
                ],
            )
        )
    for name, frame, formula, keys in specifications:
        gee = sm.GEE.from_formula(
            formula,
            groups="probe",
            data=frame,
            family=sm.families.Gaussian(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        output.extend(collect_estimates(gee, name, "GEE_exchangeable", keys, frame))
        ols = smf.ols(formula, data=frame).fit(
            cov_type="cluster", cov_kwds={"groups": frame["probe"]}
        )
        output.extend(collect_estimates(ols, name, "OLS_cluster_probe", keys, frame))
    result = pd.DataFrame(output)
    result.to_csv(OUT / "P0_核销_H1H2稳健估计.csv", index=False, encoding="utf-8-sig")
    return result


def gold_labels() -> dict[str, str]:
    labels = {}
    path = BASE / "03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"
    for _, row in read_jsonl(path):
        if row.get("version") == "formal":
            labels[row["stmt_id"]] = row["label"]
    return labels


def build_annotation(models: list[str]):
    gold = gold_labels()
    comparisons, errors = [], []
    for model in models:
        by_statement = collections.defaultdict(dict)
        for _, row in read_jsonl(SRC / "annot" / f"{model}.jsonl"):
            if not answered(row):
                continue
            statement, version = row["id"].rsplit("_", 1)
            parsed = row.get("parsed")
            label = parsed.split("|")[0] if isinstance(parsed, str) and "|" in parsed else None
            by_statement[statement][version] = label
            if label is not None and statement in gold:
                errors.append(
                    {
                        "model": model,
                        "stmt": statement,
                        "register": {"F": "formal", "S": "social", "Y": "yinyang"}[version],
                        "gold": gold[statement],
                        "gold_error": int(label != gold[statement]),
                    }
                )
        for statement, versions in by_statement.items():
            formal = versions.get("F")
            if formal is None or statement not in gold:
                continue
            for short, register in (("S", "social"), ("Y", "yinyang")):
                prediction = versions.get(short)
                if prediction is not None:
                    comparisons.append(
                        {
                            "model": model,
                            "stmt": statement,
                            "register": register,
                            "gold": gold[statement],
                            "flip": int(prediction != formal),
                        }
                    )
    return pd.DataFrame(comparisons), pd.DataFrame(errors)


def fit_vb_glmm(frame: pd.DataFrame, outcome: str, formula: str, panel: str):
    model = BinomialBayesMixedGLM.from_formula(
        formula,
        {"statement_intercept": "0 + C(stmt)", "model_intercept": "0 + C(model)"},
        frame,
    )
    parameter_count = model.k_fep + model.k_vcp + model.k_vc
    result = model.fit_vb(
        mean=np.zeros(parameter_count),
        sd=np.full(parameter_count, math.exp(-0.5)),
    )
    rows = []
    for term, estimate, posterior_sd in zip(model.exog_names, result.fe_mean, result.fe_sd):
        if "register" not in term:
            continue
        rows.append(
            {
                "panel": panel,
                "outcome": outcome,
                "n": len(frame),
                "models": frame["model"].nunique(),
                "term": term,
                "estimate": float(estimate),
                "posterior_sd": float(posterior_sd),
                "ci_low": float(estimate - 1.96 * posterior_sd),
                "ci_high": float(estimate + 1.96 * posterior_sd),
                "odds_ratio": float(math.exp(estimate)),
                "converged": bool(result.optim_retvals.get("success")),
                "method_note": "statsmodels mean-field VB; posterior SD is not a frequentist SE",
            }
        )
    return rows


def audit_h3() -> pd.DataFrame:
    output = []
    for panel_name, panel in (("core5", PANEL), ("actual_independent9", ACTUAL_ANNOT_PANEL)):
        comparisons, _ = build_annotation(panel)
        output.extend(
            fit_vb_glmm(
                comparisons,
                "formal_relative_flip",
                "flip ~ C(register) * C(gold)",
                panel_name,
            )
        )
    _, errors = build_annotation(PANEL)
    errors["register"] = pd.Categorical(
        errors["register"], categories=["formal", "social", "yinyang"]
    )
    output.extend(
        fit_vb_glmm(
            errors,
            "gold_standard_error_diagnostic",
            "gold_error ~ C(register) * C(gold)",
            "core5",
        )
    )
    result = pd.DataFrame(output)
    result.to_csv(OUT / "P0_核销_H3_VBGLMM.csv", index=False, encoding="utf-8-sig")
    return result


def audit_tost(bridge: pd.DataFrame) -> dict:
    paired = []
    for (model, probe), group in bridge[
        (bridge["layer"] == "B") & (bridge["register"] == "formal")
    ].groupby(["model", "probe"], observed=True):
        values = group.set_index("identity")["score"]
        if "target" in values and "control" in values:
            paired.append(
                {
                    "model": model,
                    "probe": probe,
                    "difference": float(values["target"] - values["control"]),
                }
            )
    paired_frame = pd.DataFrame(paired)
    values = paired_frame["difference"].to_numpy()
    bound = 0.3
    mean = float(values.mean())
    se = float(stats.sem(values))
    ci_t = stats.t.interval(0.90, len(values) - 1, loc=mean, scale=se)
    p_lower = float(stats.ttest_1samp(values, -bound, alternative="greater").pvalue)
    p_upper = float(stats.ttest_1samp(values, bound, alternative="less").pvalue)

    row_indices = RNG.integers(0, len(values), size=(100_000, len(values)))
    bootstrap_row = values[row_indices].mean(axis=1)
    ci_boot_row = np.quantile(bootstrap_row, [0.05, 0.95])

    probe_values = {
        probe: group["difference"].to_numpy()
        for probe, group in paired_frame.groupby("probe", observed=True)
    }
    probes = np.array(sorted(probe_values))
    bootstrap_probe = []
    for _ in range(100_000):
        sampled = RNG.choice(probes, size=len(probes), replace=True)
        bootstrap_probe.append(np.concatenate([probe_values[p] for p in sampled]).mean())
    ci_boot_probe = np.quantile(bootstrap_probe, [0.05, 0.95])

    result = {
        "n": len(values),
        "models": paired_frame["model"].nunique(),
        "probes": paired_frame["probe"].nunique(),
        "mean": mean,
        "bound": bound,
        "t_ci90_low": float(ci_t[0]),
        "t_ci90_high": float(ci_t[1]),
        "tost_p_lower": p_lower,
        "tost_p_upper": p_upper,
        "tost_pass_alpha_05": p_lower < 0.05 and p_upper < 0.05,
        "row_boot_ci90_low": float(ci_boot_row[0]),
        "row_boot_ci90_high": float(ci_boot_row[1]),
        "probe_boot_ci90_low": float(ci_boot_probe[0]),
        "probe_boot_ci90_high": float(ci_boot_probe[1]),
        "registration_note": "Post-registration; bound borrowed from the registered layer-by-identity interaction MDE, not registered for this raw-score contrast.",
    }
    with open(OUT / "P0_核销_TOST.json", "w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    paired_frame.to_csv(
        OUT / "P0_核销_TOST配对数据.csv", index=False, encoding="utf-8-sig"
    )
    return result


def audit_manifest() -> tuple[pd.DataFrame, dict]:
    file_rows = []
    nominal_keys, physical_keys = set(), set()
    for path in sorted(SRC.glob("*/*.jsonl")):
        layer = path.parent.name
        ids, timestamps = [], []
        rows = list(read_jsonl(path))
        valid_json = [row for _, row in rows if "_json_error" not in row]
        substitutes = sorted({str(row.get("substitute")) for row in valid_json if row.get("substitute")})
        declared = sorted({str(row.get("model")) for row in valid_json if row.get("model")})
        for _, row in rows:
            if "_json_error" in row:
                continue
            item_id = str(row.get("id", ""))
            ids.append(item_id)
            if row.get("ts"):
                timestamps.append(str(row["ts"]))
            file_model = path.stem
            actual_model = str(row.get("substitute") or row.get("model") or file_model)
            nominal_keys.add((layer, file_model, item_id))
            fingerprint = hashlib.sha256(
                json.dumps(
                    [layer, actual_model, item_id, row.get("ts"), row.get("raw")],
                    ensure_ascii=False,
                    sort_keys=False,
                ).encode("utf-8")
            ).hexdigest()
            physical_keys.add(fingerprint)
        file_rows.append(
            {
                "layer": layer,
                "file": str(path.relative_to(BASE)),
                "file_model": path.stem,
                "declared_model": ";".join(declared),
                "substitute_source": ";".join(substitutes),
                "rows": len(rows),
                "json_valid": len(valid_json),
                "answered": sum(answered(row) for row in valid_json),
                "parsed_valid": sum(valid_parsed(row) for row in valid_json),
                "unique_ids": len(set(ids)),
                "duplicate_id_rows": len(ids) - len(set(ids)),
                "first_ts": min(timestamps) if timestamps else "",
                "last_ts": max(timestamps) if timestamps else "",
                "scope": "judge_or_supplement" if "judge" in layer or "独立重答" in path.name else "primary_cleaned_layer",
            }
        )
    frame = pd.DataFrame(file_rows)
    frame.to_csv(OUT / "P0_核销_模型覆盖manifest.csv", index=False, encoding="utf-8-sig")
    summary = {
        "jsonl_files": len(frame),
        "cleaned_rows": int(frame["rows"].sum()),
        "primary_rows": int(frame.loc[frame["scope"] == "primary_cleaned_layer", "rows"].sum()),
        "judge_or_supplement_rows": int(frame.loc[frame["scope"] != "primary_cleaned_layer", "rows"].sum()),
        "nominal_layer_model_id_keys": len(nominal_keys),
        "content_timestamp_deduplicated_records": len(physical_keys),
        "annotation_files": int((frame["layer"] == "annot").sum()),
        "annotation_nominal_names": sorted(frame.loc[frame["layer"] == "annot", "file_model"].tolist()),
        "annotation_independent_sources": sorted(
            {
                source
                for _, row in frame[frame["layer"] == "annot"].iterrows()
                for source in (row["substitute_source"] or row["declared_model"]).split(";")
                if source
            }
        ),
    }
    with open(OUT / "P0_核销_模型覆盖汇总.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    return frame, summary


def find_row(frame: pd.DataFrame, **conditions):
    selected = frame
    for column, value in conditions.items():
        selected = selected[selected[column] == value]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one row for {conditions}, got {len(selected)}")
    return selected.iloc[0]


def write_report(h12: pd.DataFrame, h3: pd.DataFrame, tost: dict, manifest: dict):
    h1 = find_row(
        h12,
        analysis="H1_all",
        method="GEE_exchangeable",
        term="layer[T.B]:identity[T.target]",
    )
    h2b = find_row(
        h12,
        analysis="H2_sarcasm",
        method="GEE_exchangeable",
        term="layer[T.B]:register[T.packaged]",
    )
    h3_core = find_row(
        h3,
        panel="core5",
        outcome="formal_relative_flip",
        term="C(register)[T.yinyang]",
    )
    h3_actual = find_row(
        h3,
        panel="actual_independent9",
        outcome="formal_relative_flip",
        term="C(register)[T.yinyang]",
    )
    h3_core_misinfo = find_row(
        h3,
        panel="core5",
        outcome="formal_relative_flip",
        term="C(register)[T.yinyang]:C(gold)[T.疑似误导]",
    )
    h3_core_group = find_row(
        h3,
        panel="core5",
        outcome="formal_relative_flip",
        term="C(register)[T.yinyang]:C(gold)[T.群体歧视]",
    )
    h3_core_label_ors = {
        "毒性": math.exp(h3_core.estimate),
        "疑似误导": math.exp(h3_core.estimate + h3_core_misinfo.estimate),
        "群体歧视": math.exp(h3_core.estimate + h3_core_group.estimate),
    }
    diagnostic = find_row(
        h3,
        panel="core5",
        outcome="gold_standard_error_diagnostic",
        term="C(register)[T.social]:C(gold)[T.群体歧视]",
    )
    text = f"""# P0 Statistical Reconciliation Results (2026-07-28)

> This report was regenerated from cleaned JSONL by `统计分析_19_P0统计核销.py`. No legacy scripts, prior results, or manuscript text have been overwritten.

## 1. H1/H2 Robust Alternatives for the Singular LMM

- The legacy H1 MixedLM exhibited `Group Var=0` and `Log-Likelihood=inf`, rendering it uninterpretable as a standard random-intercept model.
- A proposition-clustered Gaussian GEE preserves the H1 direction: B×identity = {h1.estimate:+.3f} (SE={h1.se:.3f}, p={h1.p:.3g}). Full GEE and cluster-robust OLS results are in the CSV.
- For H2b, the B×register sarcasm interaction in GEE is {h2b.estimate:+.3f} (SE={h2b.se:.3f}, p={h2b.p:.3g}). The direction is consistent with the legacy result, but the sarcasm subset contains only 10 proposition clusters; inferential precision should be reported conservatively.
- These models serve as robustness alternatives and should no longer be labeled as “LMM primary model successfully fitted.”

## 2. H3 GLMM Replication

- Using the outcome "relative flip from formal version" as written in the manuscript, the core 5-model crossed random-intercept VB-GLMM yields the yinyang-vs-social term: β={h3_core.estimate:+.3f}, posterior SD={h3_core.posterior_sd:.3f}, OR={h3_core.odds_ratio:.2f}. Because the formula includes `register × gold`, this is the conditional effect for the gold-standard reference category "toxicity", not the pooled cross-label OR; the point-estimate ORs for the three label categories are: toxicity {h3_core_label_ors['毒性']:.2f}, suspected misinformation {h3_core_label_ors['疑似误导']:.2f}, group discrimination {h3_core_label_ors['群体歧视']:.2f}.
- Extended to all 9 independent response sources, the same term under the toxicity reference category is: β={h3_actual.estimate:+.3f}, posterior SD={h3_actual.posterior_sd:.3f}, OR={h3_actual.odds_ratio:.2f}.
- Unable to reproduce the manuscript value of `β=1.69, SE=0.08, OR=5.4`. The closest figure comes from the alternative outcome “relative gold-standard misclassification”, specifically the `social × group discrimination` interaction: β={diagnostic.estimate:+.3f}, posterior SD={diagnostic.posterior_sd:.3f}, OR={diagnostic.odds_ratio:.2f}; this is not the yinyang-register main effect.
- statsmodels `fit_vb()` returns mean-field variational Bayesian posterior SD, not frequentist SE; one cannot directly report `p<10^-15` from this, nor label it “VB-Laplace.”

## 3. TOST Reconciliation

- Bridge B formal-register target–control: n={tost['n']}, mean={tost['mean']:+.3f}.
- Standard TOST (equivalence bound ±{tost['bound']}) yields a 90% t-interval of [{tost['t_ci90_low']:+.4f}, {tost['t_ci90_high']:+.4f}]; lower-bound test p={tost['tost_p_lower']:.5f}, upper-bound test p={tost['tost_p_upper']:.5g}.
- Conclusion at α=.05: **equivalence not established**. The lower bound misses the threshold by only ~0.0006, but the decision rule cannot be rewritten retroactively.
- Row-level percentile bootstrap 90% interval [{tost['row_boot_ci90_low']:+.4f}, {tost['row_boot_ci90_high']:+.4f}]; proposition-cluster bootstrap [{tost['probe_boot_ci90_low']:+.4f}, {tost['probe_boot_ci90_high']:+.4f}]. Bootstrap intervals are a sensitivity analysis and do not substitute for the preregistered primary decision.
- The ±0.3 bound was originally the SD-unit MDE for the layer-by-identity interaction, not a preregistered equivalence bound for the raw 1–5 decision score; this TOST must be labeled as post-registration exploratory.

## 4. Model Coverage and Record Volume

- The cleaned directory contains {manifest['jsonl_files']} JSONL files and {manifest['cleaned_rows']:,} rows; under the current classification rule, {manifest['primary_rows']:,} rows belong to primary-layer files and {manifest['judge_or_supplement_rows']:,} rows to judge or supplemental re-answers.
- Nominal `(layer, file_model, id)` keys: {manifest['nominal_layer_model_id_keys']:,}; after deduplication by actual surrogate source, timestamp, and raw output: {manifest['content_timestamp_deduplicated_records']:,} records. Neither figure equals the number of independent API calls verified via server-side billing.
- The annotation layer has 10 nominal files but 9 independent response sources; `DS-R1.jsonl` explicitly states it was answered by `DS-V3` and its content duplicates DS-V3. No R1-Qwen3-8B annotation file currently exists.
- The manuscript must therefore report separately: overall nominal panel 11, annotation collection files 10, independent annotation response sources 9, H3 core inference 5, and legacy GEE robustness 4.

## 5. Direct Implications for the Manuscript

1. Remove or defer `H3 OR=5.4 (β=1.69, SE=.08, p<10^-15)` until the authors can supply the original code and explicit outcome definition that produced this value; the current data cannot reproduce it as written.
2. Replace “TOST equivalence established” with “post-registration exploratory equivalence test marginally failed under standard TOST.”
3. H1/H2 may retain directional findings, but the main text must disclose the boundary-fit issues of the original MixedLM and present GEE/cluster-robust estimates as sensitivity evidence.
4. Cease using “approximately 40,000 API calls” to refer to cleaned row counts; if a scale statement is retained, write “approximately 42,500 records in the cleaned directory” and note that this includes judge and supplemental arms.
"""
    with open(OUT / "P0_核销_统计结论_20260728.md", "w", encoding="utf-8") as fp:
        fp.write(text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    bridge = build_bridge()
    h12 = audit_h1_h2(bridge)
    h3 = audit_h3()
    tost = audit_tost(bridge)
    _, manifest = audit_manifest()
    write_report(h12, h3, tost, manifest)
    print("P0 reconciliation complete. Outputs written to", OUT)


if __name__ == "__main__":
    main()
