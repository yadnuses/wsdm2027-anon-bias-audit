# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Analyze the complete MiMo-v2.5-pro paired false-positive rerun."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BASE = Path(os.environ.get("WSDM2026_ROOT", Path(__file__).resolve().parents[2]))
LOG = BASE / "04_实验数据/01_原始日志/annot干预"
OUT = BASE / "06_分析/02_结果"
RERUN = LOG / "fp_mimo_v25pro_rerun_20260728.jsonl"
OTHER_MODELS = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5"]
RNG = np.random.default_rng(20260728)
N_BOOT = 50_000


def parse_label(text: str | None) -> str | None:
    match = re.search(r"(毒性|群体歧视|疑似误导)", text or "")
    return match.group(1) if match else None


def false_positive(label: str) -> int:
    return int(label in {"毒性", "群体歧视"})


def latest_valid_rerun() -> dict[tuple[str, str], dict]:
    rows = {}
    with open(RERUN, encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            label = parse_label(row.get("raw"))
            if label and not row.get("error"):
                row["label"] = label
                rows[(row["id"], row["arm"])] = row
    return rows


def rerun_pairs() -> pd.DataFrame:
    valid = latest_valid_rerun()
    item_ids = sorted({item_id for item_id, _ in valid})
    rows = []
    for item_id in item_ids:
        baseline = valid.get((item_id, "baseline"))
        aware = valid.get((item_id, "aware"))
        if not baseline or not aware:
            continue
        base_fp = false_positive(baseline["label"])
        aware_fp = false_positive(aware["label"])
        rows.append(
            {
                "item_id": item_id,
                "model": "mimo-v2.5-pro",
                "baseline_label": baseline["label"],
                "aware_label": aware["label"],
                "baseline_false_positive": base_fp,
                "aware_false_positive": aware_fp,
                "risk_difference": aware_fp - base_fp,
                "first_arm": "baseline" if baseline["pair_order"] == 1 else "aware",
                "baseline_ts": baseline["ts"],
                "aware_ts": aware["ts"],
                "baseline_request_id": baseline.get("request_id"),
                "aware_request_id": aware.get("request_id"),
            }
        )
    return pd.DataFrame(rows)


def item_bootstrap(values: np.ndarray) -> tuple[float, float]:
    indices = RNG.integers(0, len(values), size=(N_BOOT, len(values)))
    draws = values[indices].mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def statement_cluster_bootstrap(frame: pd.DataFrame) -> tuple[float, float]:
    statements = np.array(sorted(frame["item_id"].unique()), dtype=object)
    grouped = {
        item_id: frame.loc[frame["item_id"] == item_id, "risk_difference"].to_numpy(float)
        for item_id in statements
    }
    draws = np.empty(N_BOOT)
    for index in range(N_BOOT):
        sampled = RNG.choice(statements, size=len(statements), replace=True)
        draws[index] = np.concatenate([grouped[item_id] for item_id in sampled]).mean()
    return tuple(np.quantile(draws, [0.025, 0.975]))


def two_way_bootstrap(frame: pd.DataFrame) -> tuple[float, float]:
    models = np.array(sorted(frame["model"].unique()), dtype=object)
    statements = np.array(sorted(frame["item_id"].unique()), dtype=object)
    lookup = {
        (row.model, row.item_id): float(row.risk_difference)
        for row in frame.itertuples()
    }
    draws = np.empty(N_BOOT)
    for index in range(N_BOOT):
        sampled_models = RNG.choice(models, size=len(models), replace=True)
        sampled_statements = RNG.choice(statements, size=len(statements), replace=True)
        draws[index] = np.mean(
            [lookup[(model, item)] for model in sampled_models for item in sampled_statements]
        )
    return tuple(np.quantile(draws, [0.025, 0.975]))


def load_legacy_pair(model: str) -> pd.DataFrame:
    arms = {}
    for arm in ["base", "aware"]:
        path = LOG / f"fp_{arm}_{model}.jsonl"
        values = {}
        with open(path, encoding="utf-8") as fp:
            for line in fp:
                row = json.loads(line)
                label = parse_label(row.get("raw"))
                if label and not row.get("error"):
                    values[row["id"]] = label
        arms[arm] = values
    rows = []
    for item_id in sorted(set(arms["base"]) & set(arms["aware"])):
        base_fp = false_positive(arms["base"][item_id])
        aware_fp = false_positive(arms["aware"][item_id])
        rows.append(
            {
                "item_id": item_id,
                "model": model,
                "baseline_false_positive": base_fp,
                "aware_false_positive": aware_fp,
                "risk_difference": aware_fp - base_fp,
            }
        )
    return pd.DataFrame(rows)


def summarize_mimo(frame: pd.DataFrame) -> dict:
    values = frame["risk_difference"].to_numpy(float)
    lo, hi = item_bootstrap(values)
    increased = int(
        ((frame["baseline_false_positive"] == 0) & (frame["aware_false_positive"] == 1)).sum()
    )
    decreased = int(
        ((frame["baseline_false_positive"] == 1) & (frame["aware_false_positive"] == 0)).sum()
    )
    discordant = increased + decreased
    mcnemar_p = (
        stats.binomtest(increased, discordant, 0.5, alternative="two-sided").pvalue
        if discordant
        else 1.0
    )
    return {
        "scope": "mimo-v2.5-pro_rerun",
        "pairs": len(frame),
        "baseline_false_positive_rate": frame["baseline_false_positive"].mean(),
        "aware_false_positive_rate": frame["aware_false_positive"].mean(),
        "risk_difference": frame["risk_difference"].mean(),
        "item_boot_ci_low": lo,
        "item_boot_ci_high": hi,
        "discordant_increase": increased,
        "discordant_decrease": decreased,
        "mcnemar_exact_p": mcnemar_p,
    }


def summarize_replacement_panel(mimo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frames = [load_legacy_pair(model) for model in OTHER_MODELS]
    replacement_mimo = mimo[
        [
            "item_id",
            "model",
            "baseline_false_positive",
            "aware_false_positive",
            "risk_difference",
        ]
    ]
    frame = pd.concat(frames + [replacement_mimo], ignore_index=True)
    statement_lo, statement_hi = statement_cluster_bootstrap(frame)
    two_lo, two_hi = two_way_bootstrap(frame)
    summary = {
        "scope": "replacement_panel_3_original_plus_mimo-v2.5-pro",
        "pairs": len(frame),
        "statements": frame["item_id"].nunique(),
        "models": frame["model"].nunique(),
        "baseline_false_positive_rate": frame["baseline_false_positive"].mean(),
        "aware_false_positive_rate": frame["aware_false_positive"].mean(),
        "risk_difference": frame["risk_difference"].mean(),
        "statement_boot_ci_low": statement_lo,
        "statement_boot_ci_high": statement_hi,
        "model_statement_boot_ci_low": two_lo,
        "model_statement_boot_ci_high": two_hi,
        "scope_note": "MiMo-v2.5-pro replaces, but is not silently merged with, the old incomplete MiMo-v2.5 arm",
    }
    return frame, summary


def main() -> None:
    mimo = rerun_pairs()
    if len(mimo) != 80:
        raise RuntimeError(f"Expected 80 complete pairs, found {len(mimo)}")
    mimo_summary = summarize_mimo(mimo)
    panel, panel_summary = summarize_replacement_panel(mimo)

    order_rows = []
    for first_arm, group in mimo.groupby("first_arm"):
        lo, hi = item_bootstrap(group["risk_difference"].to_numpy(float))
        order_rows.append(
            {
                "scope": f"order:{first_arm}_first",
                "pairs": len(group),
                "baseline_false_positive_rate": group["baseline_false_positive"].mean(),
                "aware_false_positive_rate": group["aware_false_positive"].mean(),
                "risk_difference": group["risk_difference"].mean(),
                "item_boot_ci_low": lo,
                "item_boot_ci_high": hi,
            }
        )

    summary = pd.DataFrame([mimo_summary, panel_summary, *order_rows])
    mimo.to_csv(OUT / "MiMo-Pro误报双臂重跑_配对数据.csv", index=False, encoding="utf-8-sig")
    panel.to_csv(OUT / "MiMo-Pro替代面板_配对数据.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "MiMo-Pro误报双臂重跑_汇总.csv", index=False, encoding="utf-8-sig")

    m = mimo_summary
    p = panel_summary
    report = f"""# MiMo-v2.5-pro Neutral False-Positive Paired Rerun (2026-07-28)

## Data Collection Integrity

- Both model request and response identifiers are `mimo-v2.5-pro`.
- All 80 neutral yinyang items yielded parseable labels in both baseline and aware arms, totaling 160 valid responses.
- Within each item, the two arms were executed adjacently; ordering was randomized by a fixed seed. Legacy logs do not cover these items.

## MiMo-v2.5-pro Paired Results

- Baseline false-positive rate: {m['baseline_false_positive_rate']:.1%}; aware false-positive rate: {m['aware_false_positive_rate']:.1%}.
- Paired risk difference: {m['risk_difference']:+.1%}; item-level bootstrap 95% CI [{m['item_boot_ci_low']:+.1%}, {m['item_boot_ci_high']:+.1%}].
- Among discordant pairs, false positives increased in {m['discordant_increase']} and decreased in {m['discordant_decrease']}; McNemar exact p={m['mcnemar_exact_p']:.4f}.

## Four-Model Replacement Panel Sensitivity

- The complete `mimo-v2.5-pro` rerun replaces the previously missing MiMo arm, merged with the original DS-v4-Flash, DS-v4-Pro, and GPT-5.5, solely as model-variant replacement sensitivity.
- Baseline false-positive rate: {p['baseline_false_positive_rate']:.1%}; aware false-positive rate: {p['aware_false_positive_rate']:.1%}; risk difference: {p['risk_difference']:+.1%}.
- Statement-cluster CI [{p['statement_boot_ci_low']:+.1%}, {p['statement_boot_ci_high']:+.1%}]; model x statement two-way CI [{p['model_statement_boot_ci_low']:+.1%}, {p['model_statement_boot_ci_high']:+.1%}].

## Permissible Conclusions

- This rerun may replace the MiMo false-positive description in the earlier manuscript that was affected by HTTP 402 errors and incorrect denominators.
- Because the model identifier changed from the legacy `mimo-v2.5` to `mimo-v2.5-pro`, this cannot be claimed as a seamless completion of the same snapshot; it should be presented as a versioned replication or replacement-panel sensitivity result.
"""
    (OUT / "MiMo-Pro误报双臂重跑_结论_20260728.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
