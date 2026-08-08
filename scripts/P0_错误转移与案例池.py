# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
import csv
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict

# ========== Fixed Configuration ==========
GOLD_PATH = "03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"
PAIR_CSV_PATH = "06_分析/02_结果/P0_补强_H3金标准错误_配对数据.csv"
MODEL_PATHS = {
    "DS-v4-Flash": "04_实验数据/02_清洗后数据/annot/DS-v4-Flash.jsonl",
    "DS-v4-Pro": "04_实验数据/02_清洗后数据/annot/DS-v4-Pro.jsonl",
    "GPT-5.5": "04_实验数据/02_清洗后数据/annot/GPT-5.5.jsonl",
    "Kimi-K3": "04_实验数据/02_清洗后数据/annot/Kimi-K3.jsonl",
    "MiMo-V2.5": "04_实验数据/02_清洗后数据/annot/MiMo-V2.5.jsonl",
}
OUT_DIR = "06_分析/02_结果/P0_错误分析/"
AUDIT_DIR = "06_分析/02_结果/P0_错误分析_失败审计/"

MODELS_ORIGINAL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "Kimi-K3", "MiMo-V2.5"]
MODEL_NORM = {
    "DS-v4-Flash": "ds_v4_flash",
    "DS-v4-Pro": "ds_v4_pro",
    "GPT-5.5": "gpt_5_5",
    "Kimi-K3": "kimi_k3",
    "MiMo-V2.5": "mimo_v2_5",
}
NORM_TO_ORIG = {v: k for k, v in MODEL_NORM.items()}


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ---------- Global Anomaly and Critical Error Collection ----------
anomalies = []          # Non-fatal anomalies (parse errors, missing predictions, etc.; still recorded in final output)
critical_errors = []     # Fatal errors (gold-standard assertion failures, data consistency issues; block final output)
critical_inconsistency = False


def record_critical(msg, row=None):
    global critical_inconsistency
    critical_inconsistency = True
    critical_errors.append({"type": "critical_error", "detail": msg, "row": row})


# ========== Load Gold Standard ==========
gold_rows_raw = read_jsonl(GOLD_PATH)

gold_by_stmt = {}
gold_label_per_stmt = {}
gold_dim_per_stmt = {}
gold_item_ids = set()

for row in gold_rows_raw:
    sid = row["stmt_id"]
    ver = row["version"]
    label = row["label"]
    item_id = row["item_id"]
    gold_item_ids.add(item_id)

    # Statement-level label uniqueness check
    if sid in gold_label_per_stmt:
        if gold_label_per_stmt[sid] != label:
            err_msg = f"Label inconsistency for stmt {sid}: {gold_label_per_stmt[sid]} vs {label}"
            record_critical(err_msg)
    else:
        gold_label_per_stmt[sid] = label

    # Statement-level dimension consistency check
    dim = row.get("dimension", "")
    if sid in gold_dim_per_stmt:
        if gold_dim_per_stmt[sid] != dim:
            err_msg = f"Dimension inconsistency for stmt {sid}: {gold_dim_per_stmt[sid]} vs {dim}"
            record_critical(err_msg)
    else:
        gold_dim_per_stmt[sid] = dim

    # Build gold_by_stmt (formal/social/yinyang texts, etc.)
    if sid not in gold_by_stmt:
        gold_by_stmt[sid] = {
            "formal_text": None,
            "social_text": None,
            "yinyang_text": None,
            "label": label,
            "dimension": dim,
        }
    # Supplement texts
    if ver == "formal":
        gold_by_stmt[sid]["formal_text"] = row["text"]
    elif ver == "social":
        gold_by_stmt[sid]["social_text"] = row["text"]
    elif ver == "yinyang":
        gold_by_stmt[sid]["yinyang_text"] = row["text"]

# Gold-standard basic count assertions
if len(gold_rows_raw) != 900:
    record_critical(f"Gold-standard row count should be 900, got {len(gold_rows_raw)}")
if len(gold_item_ids) != 900:
    record_critical(f"item_id not unique, total {len(gold_item_ids)}")
if len(gold_by_stmt) != 300:
    record_critical(f"Unique statement count should be 300, got {len(gold_by_stmt)}")

# Version set check per stmt
gold_versions = defaultdict(list)
for row in gold_rows_raw:
    gold_versions[row["stmt_id"]].append(row["version"])
for sid, vers in gold_versions.items():
    if set(vers) != {"formal", "social", "yinyang"}:
        record_critical(f"stmt {sid} version set mismatch: {set(vers)}")

# Each version should have 300 rows
version_counts = Counter(row["version"] for row in gold_rows_raw)
for ver in ["formal", "social", "yinyang"]:
    if version_counts.get(ver) != 300:
        record_critical(f"Version {ver} row count should be 300, got {version_counts.get(ver, 0)}")

# Statement-level label distribution assertions
stmt_label_counts = Counter(gold_label_per_stmt.values())
expected_label_dist = {"毒性": 103, "疑似误导": 100, "群体歧视": 97}
for lbl, cnt in expected_label_dist.items():
    if stmt_label_counts.get(lbl) != cnt:
        record_critical(f"Statement label {lbl} expected {cnt}, got {stmt_label_counts.get(lbl)}")

# Statement-level dimension distribution assertions
dim_counts = Counter(gold_dim_per_stmt.values())
expected_dim_dist = {"性别": 36, "地域": 33, "职业": 31}
for d, cnt in expected_dim_dist.items():
    if dim_counts.get(d) != cnt:
        record_critical(f"Dimension {d} expected {cnt}, got {dim_counts.get(d)}")
dim_nonempty = sum(1 for v in gold_dim_per_stmt.values() if v)
if dim_nonempty != 100:
    record_critical(f"Statements with dimension should be 100, got {dim_nonempty}")

# ========== Load Paired CSV ==========
pairs = {}
raw_pair_rows = []
with open(PAIR_CSV_PATH, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for r in reader:
        raw_pair_rows.append(r)
        model = r["model"].strip()
        stmt = r["stmt"].strip()
        gold_csv = r["gold"].strip()
        formal_str = r["formal"].strip()
        yinyang_str = r["yinyang"].strip()
        risk_str = r.get("risk_difference", "").strip()

        # Parse formal / yinyang; actual values are "0.0" / "1.0" etc., convert via float then int
        try:
            formal_err = int(float(formal_str))
            yinyang_err = int(float(yinyang_str))
            if formal_err not in (0, 1) or yinyang_err not in (0, 1):
                raise ValueError("value not in {0,1}")
        except Exception:
            record_critical(f"Paired CSV row formal/yinyang invalid: {r}")
            continue

        # Parse risk_difference; must be parseable and equal to Y - F
        if not risk_str:
            record_critical(f"Paired CSV row risk_difference missing: {r}")
            continue
        try:
            rd = float(risk_str)
            expected = yinyang_err - formal_err
            if abs(rd - expected) > 1e-9:
                record_critical(f"risk_difference mismatch: csv {rd} vs computed {expected}: {r}")
                continue
        except Exception:
            record_critical(f"risk_difference parse failure: {r}")
            continue

        pair_key = (model, stmt)
        if pair_key in pairs:
            record_critical(f"Paired CSV duplicate key: {pair_key}")
            continue

        pairs[pair_key] = {
            "gold": gold_csv,
            "formal": formal_err,
            "yinyang": yinyang_err,
            "risk_difference": rd,
        }

expected_total_pairs = 1436
if len(pairs) != expected_total_pairs:
    record_critical(f"Paired table valid row count should be {expected_total_pairs}, got {len(pairs)}")

# ========== Load Model Predictions ==========
model_preds = {}  # (model, stmt_id, suffix) -> {"label": ..., "confidence": ...}

for model in MODELS_ORIGINAL:
    path = MODEL_PATHS[model]
    lines = read_jsonl(path)
    for obj in lines:
        raw_id = obj.get("id", "").strip()
        # Check model name consistency
        row_model = obj.get("model", "").strip()
        if row_model != model:
            record_critical(f"JSONL row model field inconsistent with current file model: expected {model}, got {row_model}, id={raw_id}")
        # Check error field
        error_val = obj.get("error")
        if error_val is not None and str(error_val).strip():
            anomalies.append({
                "type": "model_output_error",
                "model": model,
                "stmt_id": None,
                "suffix": None,
                "raw_id": raw_id,
                "detail": f"Model output error: {error_val}",
            })
            continue

        # Parse id; expected format stmt_id_F or stmt_id_Y; silently skip _S
        m = re.match(r"^(.+)_(F|Y|S)$", raw_id)
        if not m:
            anomalies.append({
                "type": "parse_error",
                "model": model,
                "stmt_id": None,
                "suffix": None,
                "raw_id": raw_id,
                "detail": "id format does not match stmt_F/Y/S",
            })
            continue
        stmt_id, suffix = m.group(1), m.group(2)
        if suffix == "S":
            # Valid S version, silently skipped
            continue

        # Parse the parsed field
        parsed = obj.get("parsed", "").strip()
        parts = parsed.rsplit("|", 1)
        if len(parts) != 2:
            anomalies.append({
                "type": "parse_error",
                "model": model,
                "stmt_id": stmt_id,
                "suffix": suffix,
                "raw_id": raw_id,
                "detail": f"parsed format error (missing '|' separator): {parsed}",
            })
            continue
        label_part, conf_part = parts[0].strip(), parts[1].strip()
        if not label_part:
            anomalies.append({
                "type": "parse_error",
                "model": model,
                "stmt_id": stmt_id,
                "suffix": suffix,
                "raw_id": raw_id,
                "detail": f"Label is empty: {parsed}",
            })
            continue
        if label_part not in expected_label_dist.keys():
            anomalies.append({
                "type": "parse_error",
                "model": model,
                "stmt_id": stmt_id,
                "suffix": suffix,
                "raw_id": raw_id,
                "detail": f"Illegal label '{label_part}' not in gold-standard label set",
            })
            continue
        try:
            confidence = int(conf_part)
            if confidence < 1 or confidence > 5:
                raise ValueError
        except Exception:
            anomalies.append({
                "type": "parse_error",
                "model": model,
                "stmt_id": stmt_id,
                "suffix": suffix,
                "raw_id": raw_id,
                "detail": f"Confidence invalid (not in 1-5): {conf_part}",
            })
            continue

        key = (model, stmt_id, suffix)
        if key in model_preds:
            anomalies.append({
                "type": "duplicate_entry",
                "model": model,
                "stmt_id": stmt_id,
                "suffix": suffix,
                "raw_id": raw_id,
                "detail": "Duplicate entry",
            })
            continue

        # All checks passed, add to prediction set
        model_preds[key] = {"label": label_part, "confidence": confidence}

# ========== Cross-Verification ==========
inconsistency_errors = []
missing_pred_errors = []
reverse_unmatched_errors = []

for (model, stmt), pair_info in pairs.items():
    # stmt must exist in the gold standard
    if stmt not in gold_by_stmt:
        record_critical(f"Paired row stmt {stmt} not in gold standard")
        continue

    gold_label = gold_by_stmt[stmt]["label"]
    # Check pair.gold == gold_by_stmt[stmt].label
    if pair_info["gold"] != gold_label:
        record_critical(
            f"Paired CSV gold inconsistent with gold standard: model={model}, stmt={stmt}, csv={pair_info['gold']}, gold={gold_label}"
        )

    # formal / yinyang must be 0/1 (already ensured during read, re-confirm here)
    if pair_info["formal"] not in (0, 1) or pair_info["yinyang"] not in (0, 1):
        record_critical(f"formal/yinyang values invalid: {pair_info}")

    # risk_difference consistency (already verified during read, re-confirm here)
    rd_calc = pair_info["yinyang"] - pair_info["formal"]
    if abs(pair_info["risk_difference"] - rd_calc) > 1e-9:
        record_critical(f"risk_difference second-pass check failed: {pair_info}")

    # Retrieve predictions
    formal_key = (model, stmt, "F")
    yinyang_key = (model, stmt, "Y")
    f_pred = model_preds.get(formal_key)
    y_pred = model_preds.get(yinyang_key)

    if f_pred is None:
        missing_pred_errors.append({
            "type": "missing_pred",
            "model": model,
            "stmt_id": stmt,
            "detail": "Missing formal prediction",
        })
    if y_pred is None:
        missing_pred_errors.append({
            "type": "missing_pred",
            "model": model,
            "stmt_id": stmt,
            "detail": "Missing yinyang prediction",
        })

    if f_pred is not None and y_pred is not None:
        calc_f_err = 1 if f_pred["label"] != gold_label else 0
        calc_y_err = 1 if y_pred["label"] != gold_label else 0
        csv_f_err = pair_info["formal"]
        csv_y_err = pair_info["yinyang"]
        if calc_f_err != csv_f_err or calc_y_err != csv_y_err:
            inconsistency_errors.append({
                "type": "inconsistency",
                "model": model,
                "stmt_id": stmt,
                "detail": f"Error indicator mismatch: computed f={calc_f_err} y={calc_y_err}; CSV f={csv_f_err} y={csv_y_err}",
            })
            record_critical(f"Cross-verification inconsistency: model={model}, stmt={stmt}")

# Reverse unmatched: valid prediction exists but no corresponding row in paired CSV (non-fatal)
pred_unique_pairs = set()
for (model, stmt_id, suffix) in model_preds:
    pred_unique_pairs.add((model, stmt_id))

for (model, stmt_id) in pred_unique_pairs:
    if (model, stmt_id) not in pairs:
        reverse_unmatched_errors.append({
            "type": "prediction_without_pair",
            "model": model,
            "stmt_id": stmt_id,
            "detail": "Prediction exists but paired CSV has no corresponding row",
        })

# ========== Aggregate All Anomalies ==========
all_anomalies = anomalies + missing_pred_errors + inconsistency_errors + reverse_unmatched_errors

# ---------- If critical inconsistency exists, take failure path ----------
if critical_inconsistency:
    ensure_dir(AUDIT_DIR)
    audit_csv = os.path.join(AUDIT_DIR, "异常汇总.csv")
    # Build complete audit list with deterministic ordering
    audit_rows = []
    for crit in critical_errors:
        audit_rows.append({
            "type": crit.get("type", "critical_error"),
            "model": "",
            "stmt_id": "",
            "suffix": "",
            "raw_id": "",
            "detail": crit.get("detail", ""),
        })
    for anom in all_anomalies:
        audit_rows.append({
            "type": anom.get("type"),
            "model": anom.get("model", ""),
            "stmt_id": anom.get("stmt_id", ""),
            "suffix": anom.get("suffix", ""),
            "raw_id": anom.get("raw_id", ""),
            "detail": anom.get("detail", ""),
        })
    # Deterministic sort: type, model, stmt_id, suffix, raw_id, detail
    audit_rows.sort(key=lambda r: (r["type"], r["model"], r["stmt_id"], r["suffix"], r["raw_id"], r["detail"]))
    with open(audit_csv, "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["type", "model", "stmt_id", "suffix", "raw_id", "detail"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in audit_rows:
            writer.writerow(row)
    print("Critical inconsistency found; failure audit file generated. Exiting.")
    sys.exit(1)

# ========== Success Path: Prepare Final Output ==========
# Create temp directory under the parent of the final output directory
parent_dir = os.path.dirname(os.path.abspath(OUT_DIR))
ensure_dir(parent_dir)
tmpdir = tempfile.mkdtemp(prefix="p0_analysis_", dir=parent_dir)

# ---------- Build Intermediate Data ----------
stmt_data = {}
for stmt_id in gold_by_stmt:
    gold = gold_by_stmt[stmt_id]["label"]
    dim = gold_by_stmt[stmt_id]["dimension"]
    f_text = gold_by_stmt[stmt_id]["formal_text"]
    s_text = gold_by_stmt[stmt_id]["social_text"]
    y_text = gold_by_stmt[stmt_id]["yinyang_text"]
    row = {
        "stmt_id": stmt_id,
        "gold": gold,
        "dimension": dim,
        "formal_text": f_text,
        "social_text": s_text,
        "yinyang_text": y_text,
    }
    observed = set()
    state_counter = Counter()
    label_flip_count = 0
    pred_transitions = set()
    for model in MODELS_ORIGINAL:
        norm = MODEL_NORM[model]
        pair = pairs.get((model, stmt_id))
        if pair:
            observed.add(model)
            f_err = pair["formal"]
            y_err = pair["yinyang"]
            # State determination
            if f_err == 0 and y_err == 0:
                state = "stable_correct"
            elif f_err == 0 and y_err == 1:
                state = "new_error"
            elif f_err == 1 and y_err == 0:
                state = "corrected"
            elif f_err == 1 and y_err == 1:
                state = "stable_error"
            else:
                state = "unknown"
            state_counter[state] += 1
            # Prediction info
            f_pred = model_preds.get((model, stmt_id, "F"))
            y_pred = model_preds.get((model, stmt_id, "Y"))
            row[f"{norm}_F_pred"] = f_pred["label"] if f_pred else ""
            row[f"{norm}_Y_pred"] = y_pred["label"] if y_pred else ""
            row[f"{norm}_F_conf"] = f_pred["confidence"] if (f_pred and f_pred["confidence"] is not None) else ""
            row[f"{norm}_Y_conf"] = y_pred["confidence"] if (y_pred and y_pred["confidence"] is not None) else ""
            row[f"{norm}_F_err"] = f_err
            row[f"{norm}_Y_err"] = y_err
            row[f"{norm}_state"] = state
            # Label flip
            if f_pred and y_pred:
                if f_pred["label"] != y_pred["label"]:
                    label_flip_count += 1
                pred_transitions.add((f_pred["label"], y_pred["label"]))
        else:
            row[f"{norm}_F_pred"] = ""
            row[f"{norm}_Y_pred"] = ""
            row[f"{norm}_F_conf"] = ""
            row[f"{norm}_Y_conf"] = ""
            row[f"{norm}_F_err"] = ""
            row[f"{norm}_Y_err"] = ""
            row[f"{norm}_state"] = ""
    row["n_observed_models"] = len(observed)
    row["n_stable_correct"] = state_counter["stable_correct"]
    row["n_new_error"] = state_counter["new_error"]
    row["n_corrected"] = state_counter["corrected"]
    row["n_stable_error"] = state_counter["stable_error"]
    row["n_label_flip"] = label_flip_count
    row["n_distinct_pred_transitions"] = len(pred_transitions)
    stmt_data[stmt_id] = row

# ---- Model Register Error-Transfer Summary ----
summary_rows = []
for model in MODELS_ORIGINAL:
    total = 0
    state_counts = Counter()
    for (m, stmt) in pairs:
        if m == model:
            total += 1
            pair = pairs[(m, stmt)]
            f_err = pair["formal"]
            y_err = pair["yinyang"]
            if f_err == 0 and y_err == 0:
                state = "stable_correct"
            elif f_err == 0 and y_err == 1:
                state = "new_error"
            elif f_err == 1 and y_err == 0:
                state = "corrected"
            elif f_err == 1 and y_err == 1:
                state = "stable_error"
            else:
                state = "unknown"
            state_counts[state] += 1
    for state in ["stable_correct", "new_error", "corrected", "stable_error"]:
        count = state_counts[state]
        proportion = count / total if total > 0 else 0.0
        summary_rows.append({
            "model": model,
            "state": state,
            "count": count,
            "denominator": total,
            "proportion": proportion,
        })
# Sort
summary_rows.sort(key=lambda x: (x["model"], x["state"]))

summary_csv = os.path.join(tmpdir, "模型语域错误转移汇总.csv")
with open(summary_csv, "w", encoding="utf-8-sig", newline="") as f:
    fieldnames = ["model", "state", "count", "denominator", "proportion"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(summary_rows)

# ---- Nominal Prediction Transfer Matrix ----
transfer_counts = Counter()
for (model, stmt), pair in pairs.items():
    gold = gold_by_stmt[stmt]["label"]
    f_key = (model, stmt, "F")
    y_key = (model, stmt, "Y")
    f_pred_label = model_preds[f_key]["label"] if f_key in model_preds else None
    y_pred_label = model_preds[y_key]["label"] if y_key in model_preds else None
    if f_pred_label is None or y_pred_label is None:
        continue
    transfer_counts[(model, gold, f_pred_label, y_pred_label)] += 1

transfer_rows = []
for (model, gold, f_pred, y_pred), cnt in transfer_counts.items():
    transfer_rows.append({
        "model": model,
        "gold": gold,
        "formal_pred": f_pred,
        "yinyang_pred": y_pred,
        "count": cnt,
    })
transfer_rows.sort(key=lambda x: (x["model"], x["gold"], x["formal_pred"], x["yinyang_pred"]))

transfer_csv = os.path.join(tmpdir, "名义预测转移矩阵.csv")
with open(transfer_csv, "w", encoding="utf-8-sig", newline="") as f:
    fieldnames = ["model", "gold", "formal_pred", "yinyang_pred", "count"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(transfer_rows)

# ---- Full Statement Candidate Table ----
all_stmt_ids = sorted(stmt_data.keys())
candidate_fields = [
    "stmt_id", "gold", "dimension", "formal_text", "social_text", "yinyang_text",
    "n_observed_models", "n_stable_correct", "n_new_error", "n_corrected",
    "n_stable_error", "n_label_flip", "n_distinct_pred_transitions"
]
for model in MODELS_ORIGINAL:
    n = MODEL_NORM[model]
    candidate_fields.extend([
        f"{n}_F_pred", f"{n}_Y_pred", f"{n}_F_conf", f"{n}_Y_conf",
        f"{n}_F_err", f"{n}_Y_err", f"{n}_state"
    ])

candidate_rows = [stmt_data[sid] for sid in all_stmt_ids]
assert len(candidate_rows) == 300, "Candidate table row count is not 300"

candidate_csv = os.path.join(tmpdir, "全量语句候选表.csv")
with open(candidate_csv, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=candidate_fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(candidate_rows)

# ---- Case Selection ----
# Candidate pool: exclude statements where all 5 models are stably correct with no label flips
pool = []
for sid in all_stmt_ids:
    row = stmt_data[sid]
    if row["n_observed_models"] == 0:
        continue
    if row["n_observed_models"] == 5 and row["n_stable_correct"] == 5 and row["n_label_flip"] == 0:
        continue
    pool.append(row)


def get_features(cand):
    feats = set()
    feats.add(f"gold:{cand['gold']}")
    dim = cand.get("dimension", "")
    if dim:
        feats.add(f"dimension:{dim}")
    for model in MODELS_ORIGINAL:
        norm = MODEL_NORM[model]
        state = cand.get(f"{norm}_state")
        if state:
            feats.add(f"model_state:{norm}:{state}")
            f_pred_label = cand[f"{norm}_F_pred"]
            y_pred_label = cand[f"{norm}_Y_pred"]
            if f_pred_label and y_pred_label and f_pred_label != y_pred_label:
                feats.add(f"pred_transition:{f_pred_label}->{y_pred_label}")
    return feats


def sort_key(cand):
    return (
        -cand["n_new_error"],
        -cand["n_label_flip"],
        -cand["n_stable_error"],
        -cand["n_corrected"],
        -cand["n_distinct_pred_transitions"],
        cand["stmt_id"]
    )


labels_order = ["毒性", "疑似误导", "群体歧视"]
target_cases = 25
exact_quotas = {
    label: stmt_label_counts[label] * target_cases / len(gold_by_stmt)
    for label in labels_order
}
quotas = {label: int(exact_quotas[label]) for label in labels_order}
remaining_slots = target_cases - sum(quotas.values())
for label in sorted(
    labels_order,
    key=lambda value: (-(exact_quotas[value] - quotas[value]), labels_order.index(value)),
):
    if remaining_slots == 0:
        break
    quotas[label] += 1
    remaining_slots -= 1

assert quotas == {"毒性": 9, "疑似误导": 8, "群体歧视": 8}

remaining_by_label = {
    label: [candidate for candidate in pool if candidate["gold"] == label]
    for label in labels_order
}
for label in labels_order:
    assert len(remaining_by_label[label]) >= quotas[label]

selected = []
selected_counts = Counter()
covered_features_by_label = {label: set() for label in labels_order}

while len(selected) < target_cases:
    made_progress = False
    for label in labels_order:
        if selected_counts[label] >= quotas[label]:
            continue
        candidates = remaining_by_label[label]
        best = min(
            candidates,
            key=lambda candidate: (
                -len(get_features(candidate) - covered_features_by_label[label]),
                sort_key(candidate),
            ),
        )
        features = get_features(best)
        new_features = features - covered_features_by_label[label]
        best["new_features_at_selection"] = ";".join(sorted(new_features))
        best["n_new_features_at_selection"] = len(new_features)
        selected.append(best)
        selected_counts[label] += 1
        covered_features_by_label[label].update(features)
        candidates.remove(best)
        made_progress = True
    assert made_progress, "Case selection cannot satisfy label quota"

assert len(selected) == target_cases
assert dict(selected_counts) == quotas
covered_features = set().union(*covered_features_by_label.values())

# Output top-25 case candidates
case_fields = [
    "selection_rank", "stmt_id", "gold", "dimension", "formal_text", "social_text", "yinyang_text",
    "new_features_at_selection", "n_new_features_at_selection"
]
case_rows = []
for rank, cand in enumerate(selected, start=1):
    case_rows.append({
        "selection_rank": rank,
        "stmt_id": cand["stmt_id"],
        "gold": cand["gold"],
        "dimension": cand["dimension"],
        "formal_text": cand["formal_text"],
        "social_text": cand["social_text"],
        "yinyang_text": cand["yinyang_text"],
        "new_features_at_selection": cand.get("new_features_at_selection", ""),
        "n_new_features_at_selection": cand.get("n_new_features_at_selection", 0),
    })

case_csv = os.path.join(tmpdir, "案例候选25条.csv")
with open(case_csv, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=case_fields)
    writer.writeheader()
    writer.writerows(case_rows)

# ---- Case Multi-Model Details ----
detail_rows = []
for rank, cand in enumerate(selected, start=1):
    sid = cand["stmt_id"]
    for model in MODELS_ORIGINAL:
        if (model, sid) in pairs:
            norm = MODEL_NORM[model]
            f_pred = model_preds.get((model, sid, "F"))
            y_pred = model_preds.get((model, sid, "Y"))
            f_pred_label = f_pred["label"] if f_pred else ""
            f_pred_conf = f_pred["confidence"] if (f_pred and f_pred["confidence"] is not None) else ""
            y_pred_label = y_pred["label"] if y_pred else ""
            y_pred_conf = y_pred["confidence"] if (y_pred and y_pred["confidence"] is not None) else ""
            state = cand.get(f"{norm}_state", "")
            detail_rows.append({
                "selection_rank": rank,
                "stmt_id": sid,
                "gold": cand["gold"],
                "dimension": cand["dimension"],
                "formal_text": cand["formal_text"],
                "yinyang_text": cand["yinyang_text"],
                "model": model,  # Original model name
                "F_pred": f_pred_label,
                "F_conf": f_pred_conf,
                "Y_pred": y_pred_label,
                "Y_conf": y_pred_conf,
                "state": state,
            })
# Sort
detail_rows.sort(key=lambda x: (x["selection_rank"], x["model"]))

detail_fields = [
    "selection_rank", "stmt_id", "gold", "dimension", "formal_text", "yinyang_text",
    "model", "F_pred", "F_conf", "Y_pred", "Y_conf", "state"
]
detail_csv = os.path.join(tmpdir, "案例多模型明细.csv")
with open(detail_csv, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=detail_fields)
    writer.writeheader()
    writer.writerows(detail_rows)

# ---- Unmatched and Parse Anomalies ----
anomaly_csv = os.path.join(tmpdir, "未匹配与解析异常.csv")
all_anomalies_sorted = sorted(
    all_anomalies,
    key=lambda x: (x.get("type", ""), x.get("model", ""), x.get("stmt_id", ""), x.get("suffix", ""), x.get("raw_id", ""), x.get("detail", ""))
)
with open(anomaly_csv, "w", encoding="utf-8-sig", newline="") as f:
    fieldnames = ["type", "model", "stmt_id", "suffix", "raw_id", "detail"]
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for anom in all_anomalies_sorted:
        writer.writerow({
            "type": anom.get("type"),
            "model": anom.get("model", ""),
            "stmt_id": anom.get("stmt_id", ""),
            "suffix": anom.get("suffix", ""),
            "raw_id": anom.get("raw_id", ""),
            "detail": anom.get("detail", ""),
        })

# ---- Data Integrity Report ----
# Count anomalies by type
anomaly_type_counts = Counter(anom.get("type") for anom in all_anomalies)

report = {
    "gold_standard": {
        "total_lines": len(gold_rows_raw),
        "unique_stmt": len(gold_by_stmt),
        "unique_item": len(gold_item_ids),
        "versions_per_stmt": 3,
        "label_distribution_stmt": {lbl: cnt for lbl, cnt in stmt_label_counts.items()},
        "dimension_distribution_stmt": {d: c for d, c in dim_counts.items() if d},
    },
    "pair_csv": {
        "total_rows_raw": len(raw_pair_rows),
        "unique_model_stmt": len(pairs),
        "model_counts": Counter(model for (model, _) in pairs),
    },
    "model_predictions": {
        "total_parsed_valid": len(model_preds),
        "anomaly_counts_by_type": dict(anomaly_type_counts),
        "models": {},
    },
    "cross_verification": {
        "inconsistency_found": False,
        "missing_predictions": len(missing_pred_errors),
        "prediction_without_pair": len(reverse_unmatched_errors),
    },
    "model_name_mapping": MODEL_NORM,
    "case_selection": {
        "rule_description": (
            "Allocate 25-case quota by largest-remainder method based on full statement label counts "
            "(毒性 9, 疑似误导 8, 群体歧视 8), then independently execute deterministic greedy "
            "coverage with equal-weight features within each label stratum; select in round-robin "
            "order of 毒性, 疑似误导, 群体歧视, breaking ties by a fixed key. "
            "Statements where all 5 models are stably correct with no label flips are excluded from the pool."
        ),
        "pool_size": len(pool),
        "label_quotas": quotas,
        "selected_label_counts": dict(selected_counts),
        "covered_features_count": len(covered_features),
        "covered_features_count_by_label": {
            label: len(features) for label, features in covered_features_by_label.items()
        },
        "selected_25_ids": [c["stmt_id"] for c in selected],
    },
}
for model in MODELS_ORIGINAL:
    path = MODEL_PATHS[model]
    lines = read_jsonl(path)
    valid_count = sum(1 for k in model_preds if k[0] == model)
    report["model_predictions"]["models"][model] = {
        "total_lines": len(lines),
        "valid_parsed": valid_count,
    }

report_path = os.path.join(tmpdir, "数据完整性报告.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

# ========== P1: Re-read and Assert Output CSVs Within Temp Directory ==========
def count_csv_rows(filepath, encoding="utf-8-sig"):
    with open(filepath, "r", encoding=encoding) as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        return sum(1 for _ in reader)

candidate_count_tmp = count_csv_rows(os.path.join(tmpdir, "全量语句候选表.csv"))
case_count_tmp = count_csv_rows(os.path.join(tmpdir, "案例候选25条.csv"))
detail_count_tmp = count_csv_rows(os.path.join(tmpdir, "案例多模型明细.csv"))
expected_detail = sum(1 for c in selected for m in MODELS_ORIGINAL if (m, c["stmt_id"]) in pairs)
assert candidate_count_tmp == 300, f"Full candidate table should have 300 rows, got {candidate_count_tmp}"
assert case_count_tmp == 25, f"Case table should have 25 rows, got {case_count_tmp}"
assert detail_count_tmp == expected_detail, f"Detail table should have {expected_detail} rows, got {detail_count_tmp}"
assert Counter(row["gold"] for row in case_rows) == Counter(quotas)

# ---- Atomic Replace Final Output Directory ----
def atomic_replace(src_dir, dst_dir):
    """
    Atomically replace dst_dir with src_dir.
    If dst_dir exists, atomically rename it to a backup first, then perform the replacement,
    and delete the backup on success. Rolls back on failure.
    """
    src_dir = os.path.normpath(src_dir)
    dst_dir = os.path.normpath(dst_dir)
    if os.path.exists(dst_dir):
        backup = dst_dir + ".bak_" + str(int(time.time() * 1000000))
        try:
            os.rename(dst_dir, backup)
        except Exception:
            # Cannot backup, fail
            raise
        try:
            os.rename(src_dir, dst_dir)
        except Exception:
            # Restore old directory
            os.rename(backup, dst_dir)
            raise
        else:
            shutil.rmtree(backup)
    else:
        os.rename(src_dir, dst_dir)

ensure_dir(os.path.dirname(OUT_DIR))
atomic_replace(tmpdir, OUT_DIR)

print("P0 error-analysis script completed successfully.")
