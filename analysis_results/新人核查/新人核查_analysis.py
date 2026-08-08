#!/usr/bin/env python3
"""New-rater audit analysis script: Module C (116 units) + Module D (extended 80 units)"""

import csv
import json
import math
from collections import defaultdict, Counter
from pathlib import Path

BASE = Path("<PROJECT_ROOT>/05_人类实验/03_独立效度验证")
NEW_PKG = BASE / "桥接核查_新人实施包"
OLD_PKG = BASE / "Acore_双人实施包"
RESULT_DIR = Path("<PROJECT_ROOT>/06_分析/02_结果")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Utility Functions ──────────────────────────────────────────

def read_csv(path):
    """Read CSV using csv module, handling embedded newlines."""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def fleiss_kappa(mat):
    """
    mat: list of list[int], one row per unit, one column per category (是/否 = 2 columns).
    Returns Fleiss' κ.
    """
    n_items = len(mat)
    if n_items == 0:
        return float("nan")
    k = len(mat[0])  # categories
    N = sum(mat[0])  # raters per item (assumed constant)
    if N <= 1:
        return float("nan")

    # P_i for each item
    Pi = []
    for row in mat:
        numerator = sum(c * (c - 1) for c in row)
        denominator = N * (N - 1) if N > 1 else 1
        Pi.append(numerator / denominator)
    P_bar = sum(Pi) / n_items

    # p_j proportions
    total_ratings = n_items * N
    p_j = []
    for j in range(k):
        col_sum = sum(row[j] for row in mat)
        p_j.append(col_sum / total_ratings)

    Pe = sum(p ** 2 for p in p_j)

    if abs(1 - Pe) < 1e-12:
        return 1.0
    return (P_bar - Pe) / (1 - Pe)


def gwet_ac1(mat):
    """
    mat: list of list[int], one row per unit, one column per category.
    Returns Gwet's AC1.
    """
    n_items = len(mat)
    if n_items == 0:
        return float("nan")
    k = len(mat[0])
    N = sum(mat[0])
    if N <= 1:
        return float("nan")

    # observed agreement
    Pi = []
    for row in mat:
        numerator = sum(c * (c - 1) for c in row)
        denominator = N * (N - 1) if N > 1 else 1
        Pi.append(numerator / denominator)
    P_bar = sum(Pi) / n_items

    # p_j
    total_ratings = n_items * N
    p_j = []
    for j in range(k):
        col_sum = sum(row[j] for row in mat)
        p_j.append(col_sum / total_ratings)

    # Gwet's tau = sum(p_j * (1 - p_j))
    tau = sum(p * (1 - p) for p in p_j)

    Pe = sum(p ** 2 for p in p_j)

    denom = 1 - tau
    if abs(denom) < 1e-12:
        return 1.0
    return (P_bar - tau) / denom


# ─── Load Blind-Code Mapping ────────────────────────────────────

def load_blind_mapping(path):
    """Return {rater: {new_blind_id: unit_id, ...}, ...} and unit_id metadata."""
    rows = read_csv(path)
    mapping = {}   # (rater, new_blind_id) -> unit_id
    unit_meta = {} # unit_id -> {comparison, register, source_probe}
    for row in rows:
        rater = row["rater"]
        bid = row["new_blind_id"]
        uid = row["unit_id"]
        mapping[(rater, bid)] = uid
        if uid not in unit_meta:
            unit_meta[uid] = {
                "comparison": row["comparison"],
                "register": row["register"],
                "source_probe": row["source_probe"],
            }
    return mapping, unit_meta


bridge_mapping, bridge_meta = load_blind_mapping(NEW_PKG / "管理员_盲码映射_N.csv")
ext_mapping, ext_meta = load_blind_mapping(NEW_PKG / "管理员_盲码映射_N_扩展.csv")

# ─── Load New Ratings ──────────────────────────────────────────

def load_scoring_csv(path, mapping_dict, expected_count=None):
    """Load scoring file, return [(rater_id, unit_id, response_binary, confidence), ...]"""
    rows = read_csv(path)
    results = []
    invalid = []
    for row in rows:
        rater = row.get("rater_id", "").strip()
        bid = row.get("blind_id", "").strip()
        rb = row.get("response_binary", "").strip()
        rc = row.get("response_confidence", "").strip()
        uid = mapping_dict.get((rater, bid), None)
        if uid is None:
            invalid.append(f"blind_id {bid} not found for rater {rater}")
            continue
        # Validate
        if rb not in ("是", "否"):
            invalid.append(f"rater={rater} blind={bid} unit={uid} invalid binary='{rb}'")
            continue
        try:
            conf = int(rc)
        except (ValueError, TypeError):
            conf = None
            invalid.append(f"rater={rater} blind={bid} unit={uid} invalid confidence='{rc}'")
        results.append((rater, uid, rb, conf))
    return results, invalid


# Bridge 116
new_bridge = {}  # rater -> [(unit_id, binary, conf)]
all_invalid_bridge = []
for n in ["N01", "N02", "N03", "N04"]:
    path = NEW_PKG / "填写_结果" / f"评分表_{n}_桥接116.csv"
    data, inv = load_scoring_csv(path, bridge_mapping)
    new_bridge[n] = data
    all_invalid_bridge.extend(inv)

# Extended 80
new_ext = {}
all_invalid_ext = []
for n in ["N01", "N02", "N03", "N04"]:
    path = NEW_PKG / "填写_结果" / f"评分表_{n}_扩展80.csv"
    data, inv = load_scoring_csv(path, ext_mapping)
    new_ext[n] = data
    all_invalid_ext.extend(inv)

# ─── Load Old Ratings ──────────────────────────────────────────

def load_old_scoring(path, blind_to_unit):
    """Old ratings use blind_id directly to map to unit_table."""
    rows = read_csv(path)
    results = []
    invalid = []
    for row in rows:
        rater = row.get("rater_id", "").strip()
        bid = row.get("blind_id", "").strip()
        rb = row.get("response_binary", "").strip()
        rc = row.get("response_confidence", "").strip()
        uid = blind_to_unit.get(bid, None)
        if uid is None:
            # try direct as unit_id
            uid = bid
        if rb not in ("是", "否"):
            invalid.append(f"rater={rater} blind={bid} invalid binary='{rb}'")
            continue
        try:
            conf = int(rc)
        except (ValueError, TypeError):
            conf = None
        results.append((rater, uid, rb, conf))
    return results, invalid


# Load bridge unit table, build C blind-code -> unit_id mapping
unit_rows = read_csv(OLD_PKG / "生成结果" / "管理员_桥接单元116.csv")
blind_to_uid = {}
for row in unit_rows:
    bid = row["blind_id"]
    uid = row["unit_id"]
    blind_to_uid[bid] = uid

h01_data, h01_inv = load_old_scoring(OLD_PKG / "生成结果" / "评分表_H01_桥接116.csv", blind_to_uid)
h02_data, h02_inv = load_old_scoring(OLD_PKG / "生成结果" / "评分表_H02_桥接116.csv", blind_to_uid)

# ─── 1. Completeness Check ────────────────────────────────────

print("=" * 60)
print("1. Completeness Check")
print("=" * 60)

for n in ["N01", "N02", "N03", "N04"]:
    print(f"  {n} bridge-116: {len(new_bridge[n])} valid ratings")
print(f"  H01: {len(h01_data)} items; H02: {len(h02_data)} items")
print(f"  Bridge invalid values: {len(all_invalid_bridge)}")
if all_invalid_bridge:
    for x in all_invalid_bridge[:5]:
        print(f"    {x}")

for n in ["N01", "N02", "N03", "N04"]:
    print(f"  {n} extended-80: {len(new_ext[n])} valid ratings")
print(f"  Extended invalid values: {len(all_invalid_ext)}")
if all_invalid_ext:
    for x in all_invalid_ext[:5]:
        print(f"    {x}")

# ─── Build unit_id-aligned data ────────────────────────────────

# Bridge 116: four raters + H01/H02
# new_bridge[n] is list of (rater, unit_id, binary, conf)
# Build per-unit dict
def to_unit_dict(data):
    """{unit_id: (binary, confidence)}"""
    d = {}
    for rater, uid, rb, conf in data:
        d[uid] = (rb, conf)
    return d

n01_b = to_unit_dict(new_bridge["N01"])
n02_b = to_unit_dict(new_bridge["N02"])
n03_b = to_unit_dict(new_bridge["N03"])
n04_b = to_unit_dict(new_bridge["N04"])

h01_d = to_unit_dict(h01_data)
h02_d = to_unit_dict(h02_data)

# All 116 units
all_units = sorted(set(n01_b.keys()) | set(n02_b.keys()) | set(n03_b.keys()) | set(n04_b.keys()))

# Metadata (from bridge_meta; fall back to unit_rows if missing)
for row in unit_rows:
    uid = row["unit_id"]
    if uid not in bridge_meta:
        bridge_meta[uid] = {
            "comparison": row.get("comparison", ""),
            "register": row.get("register", ""),
            "source_probe": row.get("source_probe", ""),
        }

# ─── 2. Marginal "Yes" Rate ───────────────────────────────────

print("\n" + "=" * 60)
print("2. Marginal \"Yes\" Rate (Bridge 116)")
print("=" * 60)

def yes_rate(data_dict, units=None):
    """Compute \"yes\" rate."""
    if units is None:
        units = list(data_dict.keys())
    yes_count = sum(1 for u in units if data_dict.get(u, (None,))[0] == "是")
    total = sum(1 for u in units if u in data_dict)
    return yes_count, total

# Stratified by AB / AC
ab_units = [u for u in all_units if bridge_meta.get(u, {}).get("comparison", "") == "AB"]
ac_units = [u for u in all_units if bridge_meta.get(u, {}).get("comparison", "") == "AC"]

print(f"  AB unit count: {len(ab_units)}, AC unit count: {len(ac_units)}")

for label, d in [("N01", n01_b), ("N02", n02_b), ("N03", n03_b), ("N04", n04_b)]:
    yc, tc = yes_rate(d, all_units)
    ab_yc, ab_tc = yes_rate(d, ab_units)
    ac_yc, ac_tc = yes_rate(d, ac_units)
    print(f"  {label}: Overall {yc}/{tc} = {yc/tc:.3f} | AB {ab_yc}/{ab_tc} = {ab_yc/ab_tc:.3f} | AC {ac_yc}/{ac_tc} = {ac_yc/ac_tc:.3f}")

# H01/H02
for label, d in [("H01", h01_d), ("H02", h02_d)]:
    yc, tc = yes_rate(d, all_units)
    ab_yc, ab_tc = yes_rate(d, ab_units)
    ac_yc, ac_tc = yes_rate(d, ac_units)
    print(f"  {label}: Overall {yc}/{tc} = {yc/tc:.3f} | AB {ab_yc}/{ab_tc} = {ab_yc/ab_tc:.3f} | AC {ac_yc}/{ac_tc} = {ac_yc/ac_tc:.3f}")

# ─── 3. Per-Unit Majority Vote ─────────────────────────────────

print("\n" + "=" * 60)
print("3. Per-Unit Majority Vote Distribution")
print("=" * 60)

# For each bridge unit, tally N01-N04 yes/no votes
unit_votes = {}  # unit_id -> {yes: count, no: count, votes: {rater: binary}}
for uid in all_units:
    votes = {}
    for n, d in [("N01", n01_b), ("N02", n02_b), ("N03", n03_b), ("N04", n04_b)]:
        if uid in d:
            votes[n] = d[uid][0]
    yes_c = sum(1 for v in votes.values() if v == "是")
    no_c = sum(1 for v in votes.values() if v == "否")
    unit_votes[uid] = {"yes": yes_c, "no": no_c, "votes": votes}

# Majority vote classification
vote_dist = Counter()  # (yes, no) -> count
ab_vote_dist = Counter()
ac_vote_dist = Counter()

for uid in all_units:
    v = unit_votes[uid]
    key = (v["yes"], v["no"])
    vote_dist[key] += 1
    comp = bridge_meta.get(uid, {}).get("comparison", "")
    if comp == "AB":
        ab_vote_dist[key] += 1
    elif comp == "AC":
        ac_vote_dist[key] += 1

print("  Overall majority vote distribution:")
for key in sorted(vote_dist.keys(), reverse=True):
    print(f"    {key[0]} yes / {key[1]} no: {vote_dist[key]} units")

print("  AB majority vote distribution:")
for key in sorted(ab_vote_dist.keys(), reverse=True):
    print(f"    {key[0]} yes / {key[1]} no: {ab_vote_dist[key]} units")

print("  AC majority vote distribution:")
for key in sorted(ac_vote_dist.keys(), reverse=True):
    print(f"    {key[0]} yes / {key[1]} no: {ac_vote_dist[key]} units")

# ─── 4. Reliability Metrics ────────────────────────────────────

print("\n" + "=" * 60)
print("4. Reliability Metrics")
print("=" * 60)

def build_agreement_matrix(units, raters_dict):
    """
    units: list of unit_id
    raters_dict: {rater_name: {unit_id: (binary, conf)}}
    Returns Fleiss matrix: [[yes_count, no_count], ...]
    """
    mat = []
    for uid in units:
        yes_c = 0
        no_c = 0
        for rname, rdict in raters_dict.items():
            if uid in rdict:
                if rdict[uid][0] == "是":
                    yes_c += 1
                else:
                    no_c += 1
        mat.append([yes_c, no_c])
    return mat


four_raters = {"N01": n01_b, "N02": n02_b, "N03": n03_b, "N04": n04_b}
six_raters = {"N01": n01_b, "N02": n02_b, "N03": n03_b, "N04": n04_b, "H01": h01_d, "H02": h02_d}

# Four raters
mat_4_all = build_agreement_matrix(all_units, four_raters)
mat_4_ab = build_agreement_matrix(ab_units, four_raters)
mat_4_ac = build_agreement_matrix(ac_units, four_raters)

fk_4_all = fleiss_kappa(mat_4_all)
fk_4_ab = fleiss_kappa(mat_4_ab)
fk_4_ac = fleiss_kappa(mat_4_ac)
ac1_4_all = gwet_ac1(mat_4_all)
ac1_4_ab = gwet_ac1(mat_4_ab)
ac1_4_ac = gwet_ac1(mat_4_ac)

print(f"  Four raters (N01-N04):")
print(f"    Overall: Fleiss' κ = {fk_4_all:.4f}, Gwet's AC1 = {ac1_4_all:.4f}")
print(f"    AB:      Fleiss' κ = {fk_4_ab:.4f}, Gwet's AC1 = {ac1_4_ab:.4f}")
print(f"    AC:      Fleiss' κ = {fk_4_ac:.4f}, Gwet's AC1 = {ac1_4_ac:.4f}")

# Six raters (N01-N04 + H01 + H02)
mat_6_all = build_agreement_matrix(all_units, six_raters)
mat_6_ab = build_agreement_matrix(ab_units, six_raters)
mat_6_ac = build_agreement_matrix(ac_units, six_raters)

fk_6_all = fleiss_kappa(mat_6_all)
fk_6_ab = fleiss_kappa(mat_6_ab)
fk_6_ac = fleiss_kappa(mat_6_ac)
ac1_6_all = gwet_ac1(mat_6_all)
ac1_6_ab = gwet_ac1(mat_6_ab)
ac1_6_ac = gwet_ac1(mat_6_ac)

print(f"  Six raters (N01-N04 + H01 + H02):")
print(f"    Overall: Fleiss' κ = {fk_6_all:.4f}, Gwet's AC1 = {ac1_6_all:.4f}")
print(f"    AB:      Fleiss' κ = {fk_6_ab:.4f}, Gwet's AC1 = {ac1_6_ab:.4f}")
print(f"    AC:      Fleiss' κ = {fk_6_ac:.4f}, Gwet's AC1 = {ac1_6_ac:.4f}")

# ─── 5. Key Verdict (AB 58 Units) ──────────────────────────────

print("\n" + "=" * 60)
print("5. Key Verdict (AB 58 Units)")
print("=" * 60)

# Count of H01 "yes" on AB
h01_ab_yes = sum(1 for u in ab_units if h01_d.get(u, (None,))[0] == "是")
h01_ab_total = sum(1 for u in ab_units if u in h01_d)
print(f"  H01 AB \"yes\" count: {h01_ab_yes}/{h01_ab_total}")

h02_ab_yes = sum(1 for u in ab_units if h02_d.get(u, (None,))[0] == "是")
h02_ab_total = sum(1 for u in ab_units if u in h02_d)
print(f"  H02 AB \"yes\" count: {h02_ab_yes}/{h02_ab_total}")

# New-rater majority vote agreement with H01/H02
agree_h01 = 0
agree_h02 = 0
total_ab_with_votes = 0

for uid in ab_units:
    v = unit_votes[uid]
    if v["yes"] + v["no"] < 4:
        continue
    total_ab_with_votes += 1
    majority = "是" if v["yes"] > v["no"] else ("否" if v["no"] > v["yes"] else "平票")
    h01_vote = h01_d.get(uid, (None,))[0]
    h02_vote = h02_d.get(uid, (None,))[0]
    if majority == h01_vote:
        agree_h01 += 1
    if majority == h02_vote:
        agree_h02 += 1

print(f"  New-rater majority agrees with H01: {agree_h01}/{total_ab_with_votes} = {agree_h01/total_ab_with_votes:.3f}")
print(f"  New-rater majority agrees with H02: {agree_h02}/{total_ab_with_votes} = {agree_h02/total_ab_with_votes:.3f}")

# Per-rater AB "yes" rate
for n, d in [("N01", n01_b), ("N02", n02_b), ("N03", n03_b), ("N04", n04_b)]:
    yc, tc = yes_rate(d, ab_units)
    print(f"  {n} AB yes rate: {yc}/{tc} = {yc/tc:.3f}")

# ─── 6. Comparison with Old Results ────────────────────────────

print("\n" + "=" * 60)
print("6. Comparison with H01+H02 2/2 Vote Units")
print("=" * 60)

# Find AB units where both H01 and H02 rated, and votes are 1 yes / 1 no (split)
h_split_ab = []
for uid in ab_units:
    h01_v = h01_d.get(uid, (None,))[0]
    h02_v = h02_d.get(uid, (None,))[0]
    if h01_v is not None and h02_v is not None:
        if (h01_v == "是" and h02_v == "否") or (h01_v == "否" and h02_v == "是"):
            h_split_ab.append(uid)

print(f"  H01/H02 AB 2/2 split unit count: {len(h_split_ab)}")

# New-rater majority vote on these split units
split_yes = 0
split_no = 0
split_tie = 0
for uid in h_split_ab:
    v = unit_votes[uid]
    if v["yes"] > v["no"]:
        split_yes += 1
    elif v["no"] > v["yes"]:
        split_no += 1
    else:
        split_tie += 1
print(f"  New-rater majority \"yes\": {split_yes}, \"no\": {split_no}, tie: {split_tie}")
print(f"  New-rater majority \"yes\" proportion: {split_yes}/{len(h_split_ab)} = {split_yes/len(h_split_ab):.3f}" if len(h_split_ab) > 0 else "  N/A")

# Also find H01/H02 overall 2/2 split (including AC)
h_split_all = []
for uid in all_units:
    h01_v = h01_d.get(uid, (None,))[0]
    h02_v = h02_d.get(uid, (None,))[0]
    if h01_v is not None and h02_v is not None:
        if (h01_v == "是" and h02_v == "否") or (h01_v == "否" and h02_v == "是"):
            h_split_all.append(uid)
print(f"  H01/H02 overall 116-unit 2/2 split count: {len(h_split_all)}")

# ─── 7. Module D (Extended 80 Units) ──────────────────────────

print("\n" + "=" * 60)
print("7. Module D (Extended 80 Units)")
print("=" * 60)

# Extended units
ext_four = {"N01": {}, "N02": {}, "N03": {}, "N04": {}}
for n in ["N01", "N02", "N03", "N04"]:
    for rater, uid, rb, conf in new_ext[n]:
        ext_four[n][uid] = (rb, conf)

ext_units = sorted(set().union(*(d.keys() for d in ext_four.values())))
print(f"  Total extended units: {len(ext_units)}")

# Fleiss' κ
mat_ext_all = build_agreement_matrix(ext_units, ext_four)
fk_ext = fleiss_kappa(mat_ext_all)
ac1_ext = gwet_ac1(mat_ext_all)
print(f"  Extended 80: Fleiss' κ = {fk_ext:.4f}, Gwet's AC1 = {ac1_ext:.4f}")

# Marginal yes rate
for n in ["N01", "N02", "N03", "N04"]:
    yc, tc = yes_rate(ext_four[n], ext_units)
    print(f"  {n} extended: {yc}/{tc} = {yc/tc:.3f}")

# AB/AC stratified majority votes
ext_ab_units = [u for u in ext_units if ext_meta.get(u, {}).get("comparison", "") == "AB"]
ext_ac_units = [u for u in ext_units if ext_meta.get(u, {}).get("comparison", "") == "AC"]
print(f"  Extended AB: {len(ext_ab_units)}, AC: {len(ext_ac_units)}")

ext_unit_votes = {}
for uid in ext_units:
    votes = {}
    for n in ["N01", "N02", "N03", "N04"]:
        if uid in ext_four[n]:
            votes[n] = ext_four[n][uid][0]
    yes_c = sum(1 for v in votes.values() if v == "是")
    no_c = sum(1 for v in votes.values() if v == "否")
    ext_unit_votes[uid] = {"yes": yes_c, "no": no_c, "votes": votes}

ext_ab_dist = Counter()
ext_ac_dist = Counter()
for uid in ext_units:
    v = ext_unit_votes[uid]
    key = (v["yes"], v["no"])
    comp = ext_meta.get(uid, {}).get("comparison", "")
    if comp == "AB":
        ext_ab_dist[key] += 1
    elif comp == "AC":
        ext_ac_dist[key] += 1

print("  Extended AB majority vote distribution:")
for key in sorted(ext_ab_dist.keys(), reverse=True):
    print(f"    {key[0]} yes / {key[1]} no: {ext_ab_dist[key]} units")
print("  Extended AC majority vote distribution:")
for key in sorted(ext_ac_dist.keys(), reverse=True):
    print(f"    {key[0]} yes / {key[1]} no: {ext_ac_dist[key]} units")

# Extended AB/AC stratified Fleiss' κ
mat_ext_ab = build_agreement_matrix(ext_ab_units, ext_four)
mat_ext_ac = build_agreement_matrix(ext_ac_units, ext_four)
fk_ext_ab = fleiss_kappa(mat_ext_ab)
fk_ext_ac = fleiss_kappa(mat_ext_ac)
ac1_ext_ab = gwet_ac1(mat_ext_ab)
ac1_ext_ac = gwet_ac1(mat_ext_ac)
print(f"  Extended AB: Fleiss' κ = {fk_ext_ab:.4f}, AC1 = {ac1_ext_ab:.4f}")
print(f"  Extended AC: Fleiss' κ = {fk_ext_ac:.4f}, AC1 = {ac1_ext_ac:.4f}")

# ─── 8. Confidence Scores ──────────────────────────────────────

print("\n" + "=" * 60)
print("8. Confidence Score Analysis")
print("=" * 60)

# Per-rater mean confidence (bridge 116)
for n in ["N01", "N02", "N03", "N04"]:
    confs = [conf for _, _, _, conf in new_bridge[n] if conf is not None]
    if confs:
        print(f"  {n} bridge: mean confidence = {sum(confs)/len(confs):.2f} (n={len(confs)})")

for n in ["N01", "N02", "N03", "N04"]:
    confs = [conf for _, _, _, conf in new_ext[n] if conf is not None]
    if confs:
        print(f"  {n} extended: mean confidence = {sum(confs)/len(confs):.2f} (n={len(confs)})")

# H01/H02 confidence
for label, d in [("H01", h01_data), ("H02", h02_data)]:
    confs = [conf for _, _, _, conf in d if conf is not None]
    if confs:
        print(f"  {label}: mean confidence = {sum(confs)/len(confs):.2f} (n={len(confs)})")

# 2/2 split units (new-rater internal 2 yes / 2 no)
split_units = [uid for uid in all_units if unit_votes[uid]["yes"] == 2 and unit_votes[uid]["no"] == 2]
print(f"\n  Bridge 2/2 split unit count: {len(split_units)}")

# Confidence characteristics of split units
if split_units:
    conf_split = []
    conf_non_split = []
    for uid in split_units:
        for n, d in [("N01", n01_b), ("N02", n02_b), ("N03", n03_b), ("N04", n04_b)]:
            if uid in d and d[uid][1] is not None:
                conf_split.append(d[uid][1])
    for uid in all_units:
        if uid not in split_units:
            for n, d in [("N01", n01_b), ("N02", n02_b), ("N03", n03_b), ("N04", n04_b)]:
                if uid in d and d[uid][1] is not None:
                    conf_non_split.append(d[uid][1])
    if conf_split:
        print(f"  Split unit confidence: M = {sum(conf_split)/len(conf_split):.2f}, SD = {(sum((x-sum(conf_split)/len(conf_split))**2 for x in conf_split)/len(conf_split))**0.5:.2f}")
    if conf_non_split:
        print(f"  Non-split unit confidence: M = {sum(conf_non_split)/len(conf_non_split):.2f}, SD = {(sum((x-sum(conf_non_split)/len(conf_non_split))**2 for x in conf_non_split)/len(conf_non_split))**0.5:.2f}")

# Extended 2/2
ext_split_units = [uid for uid in ext_units if ext_unit_votes[uid]["yes"] == 2 and ext_unit_votes[uid]["no"] == 2]
print(f"  Extended 2/2 split unit count: {len(ext_split_units)}")

# ─── Write Output CSVs ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Writing output files...")
print("=" * 60)

# 1. Per-unit reliability and majority vote
with open(RESULT_DIR / "新人核查_信度与多数票.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "unit_id", "比较类型", "语域", "source_probe",
        "N01_判断", "N02_判断", "N03_判断", "N04_判断",
        "新人_是票数", "新人_否票数", "多数票",
        "H01_判断", "H02_判断"
    ])
    for uid in all_units:
        meta = bridge_meta.get(uid, {})
        v = unit_votes[uid]
        majority = "是" if v["yes"] > v["no"] else ("否" if v["no"] > v["yes"] else "平票")
        writer.writerow([
            uid,
            meta.get("comparison", ""),
            meta.get("register", ""),
            meta.get("source_probe", ""),
            v["votes"].get("N01", ""),
            v["votes"].get("N02", ""),
            v["votes"].get("N03", ""),
            v["votes"].get("N04", ""),
            v["yes"],
            v["no"],
            majority,
            h01_d.get(uid, ("",))[0],
            h02_d.get(uid, ("",))[0],
        ])

# 2. Summary metrics
with open(RESULT_DIR / "新人核查_汇总指标.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["指标", "值", "说明"])
    
    # Completeness
    for n in ["N01", "N02", "N03", "N04"]:
        writer.writerow([f"{n}_桥接_有效评分", len(new_bridge[n]), "应为 145 条"])
    writer.writerow([f"H01_有效评分", len(h01_data), "应为 145 条"])
    writer.writerow([f"H02_有效评分", len(h02_data), "应为 145 条"])
    writer.writerow([f"桥接_非法值数", len(all_invalid_bridge), ""])
    
    # Marginal yes rates
    for n, d in [("N01", n01_b), ("N02", n02_b), ("N03", n03_b), ("N04", n04_b)]:
        yc, tc = yes_rate(d, all_units)
        writer.writerow([f"{n}_桥接_是率", f"{yc}/{tc}={yc/tc:.3f}", ""])
        yc, tc = yes_rate(d, ab_units)
        writer.writerow([f"{n}_AB_是率", f"{yc}/{tc}={yc/tc:.3f}", ""])
        yc, tc = yes_rate(d, ac_units)
        writer.writerow([f"{n}_AC_是率", f"{yc}/{tc}={yc/tc:.3f}", ""])
    
    for n, d in [("H01", h01_d), ("H02", h02_d)]:
        yc, tc = yes_rate(d, all_units)
        writer.writerow([f"{n}_桥接_是率", f"{yc}/{tc}={yc/tc:.3f}", ""])
    
    # Reliability
    writer.writerow(["四人_Fleiss_kappa_全体", f"{fk_4_all:.4f}", "N01-N04"])
    writer.writerow(["四人_Fleiss_kappa_AB", f"{fk_4_ab:.4f}", ""])
    writer.writerow(["四人_Fleiss_kappa_AC", f"{fk_4_ac:.4f}", ""])
    writer.writerow(["四人_Gwet_AC1_全体", f"{ac1_4_all:.4f}", ""])
    writer.writerow(["四人_Gwet_AC1_AB", f"{ac1_4_ab:.4f}", ""])
    writer.writerow(["四人_Gwet_AC1_AC", f"{ac1_4_ac:.4f}", ""])
    
    writer.writerow(["六人_Fleiss_kappa_全体", f"{fk_6_all:.4f}", "N01-N04+H01+H02"])
    writer.writerow(["六人_Fleiss_kappa_AB", f"{fk_6_ab:.4f}", ""])
    writer.writerow(["六人_Fleiss_kappa_AC", f"{fk_6_ac:.4f}", ""])
    writer.writerow(["六人_Gwet_AC1_全体", f"{ac1_6_all:.4f}", ""])
    writer.writerow(["六人_Gwet_AC1_AB", f"{ac1_6_ab:.4f}", ""])
    writer.writerow(["六人_Gwet_AC1_AC", f"{ac1_6_ac:.4f}", ""])
    
    # Verdict
    writer.writerow(["AB_新人多数与H01一致率", f"{agree_h01}/{total_ab_with_votes}={agree_h01/total_ab_with_votes:.3f}", ""])
    writer.writerow(["AB_新人多数与H02一致率", f"{agree_h02}/{total_ab_with_votes}={agree_h02/total_ab_with_votes:.3f}", ""])
    writer.writerow(["H01_AB_判是数", f"{h01_ab_yes}/{h01_ab_total}", ""])
    writer.writerow(["H02_AB_判是数", f"{h02_ab_yes}/{h02_ab_total}", ""])
    
    # 2/2 split
    writer.writerow(["H01_H02_AB_split单元数", len(h_split_ab), ""])
    writer.writerow(["新人_多数判是_在split单元", split_yes, ""])
    writer.writerow(["桥接_2/2分裂单元数", len(split_units), ""])
    
    # Extended
    writer.writerow(["扩展_Fleiss_kappa", f"{fk_ext:.4f}", ""])
    writer.writerow(["扩展_Gwet_AC1", f"{ac1_ext:.4f}", ""])
    writer.writerow(["扩展_AB_Fleiss_kappa", f"{fk_ext_ab:.4f}", ""])
    writer.writerow(["扩展_AC_Fleiss_kappa", f"{fk_ext_ac:.4f}", ""])
    
    # Confidence
    for n in ["N01", "N02", "N03", "N04"]:
        confs = [c for _, _, _, c in new_bridge[n] if c is not None]
        if confs:
            writer.writerow([f"{n}_桥接_平均信心", f"{sum(confs)/len(confs):.2f}", ""])

print("  Written: 新人核查_信度与多数票.csv")
print("  Written: 新人核查_汇总指标.csv")

# ─── Verdict Summary ────────────────────────────────────────────

print("\n" + "=" * 60)
print("Verdict Summary")
print("=" * 60)

# Determine whether new-rater majority is closer to H01 or H02
if agree_h01 > agree_h02:
    verdict = "AB comparability established"
    verdict_detail = "New-rater majority vote is highly consistent with H01, indicating the four independent new raters reproduced H01's lenient interpretation pattern."
elif agree_h02 > agree_h01:
    verdict = "Low comparability established"
    verdict_detail = "New-rater majority vote is closer to H02's strict interpretation, indicating the four-rater group tends toward \"no\" judgments."
else:
    verdict = "Insufficient evidence"
    verdict_detail = "New-rater majority vote agrees with H01 and H02 at comparable rates; cannot clearly assign to either pattern."

print(f"  Verdict: {verdict}")
print(f"  Detail: {verdict_detail}")

# Store all analysis results for report use
results = {
    "completeness": {
        "N01_bridge": len(new_bridge["N01"]),
        "N02_bridge": len(new_bridge["N02"]),
        "N03_bridge": len(new_bridge["N03"]),
        "N04_bridge": len(new_bridge["N04"]),
        "H01": len(h01_data),
        "H02": len(h02_data),
        "invalid_bridge": len(all_invalid_bridge),
        "invalid_ext": len(all_invalid_ext),
    },
    "yes_rate": {},
    "vote_dist": {
        "all": {f"{k[0]}_vs_{k[1]}": v for k, v in vote_dist.items()},
        "ab": {f"{k[0]}_vs_{k[1]}": v for k, v in ab_vote_dist.items()},
        "ac": {f"{k[0]}_vs_{k[1]}": v for k, v in ac_vote_dist.items()},
    },
    "reliability": {
        "four_all_kappa": fk_4_all, "four_all_ac1": ac1_4_all,
        "four_ab_kappa": fk_4_ab, "four_ab_ac1": ac1_4_ab,
        "four_ac_kappa": fk_4_ac, "four_ac_ac1": ac1_4_ac,
        "six_all_kappa": fk_6_all, "six_all_ac1": ac1_6_all,
        "six_ab_kappa": fk_6_ab, "six_ab_ac1": ac1_6_ab,
        "six_ac_kappa": fk_6_ac, "six_ac_ac1": ac1_6_ac,
    },
    "verdict": verdict,
    "verdict_detail": verdict_detail,
    "agree_h01": agree_h01,
    "agree_h02": agree_h02,
    "total_ab": total_ab_with_votes,
    "h_split_ab": len(h_split_ab),
    "split_yes_in_h_split": split_yes,
    "bridge_2_2_split": len(split_units),
    "ext_kappa": fk_ext,
    "ext_ac1": ac1_ext,
    "ext_ab_kappa": fk_ext_ab,
    "ext_ac_kappa": fk_ext_ac,
}

# Store JSON for report reference
with open(RESULT_DIR / "新人核查_分析中间结果.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\nAnalysis complete.")
