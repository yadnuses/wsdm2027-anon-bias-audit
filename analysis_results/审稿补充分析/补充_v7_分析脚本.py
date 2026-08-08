#!/usr/bin/env python3
"""
Supplementary analysis script — responding to reviewer comments (v7)
Generates result files with prefix 补充_v7_, does not modify any existing files.
"""
import csv, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

RESULT_DIR = Path("<PROJECT_ROOT>/06_分析/02_结果")
CLEAN_DIR  = Path("<PROJECT_ROOT>/04_实验数据/02_清洗后数据")
HUMAN_DIR  = Path("<PROJECT_ROOT>/05_人类实验/03_独立效度验证/Acore_双人实施包/生成结果")
OUT_DIR    = RESULT_DIR
SUMMARY_DIR = Path("<PROJECT_ROOT>/07_论文撰写/评审模拟/round1_补充分析")

def read_csv(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fieldnames):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

# ============================================================
# Task 1: Five-model intervention panel (including Kimi-K3)
# ============================================================
print("=" * 60)
print("Task 1: Five-model intervention panel")
print("=" * 60)

intervention = read_csv(RESULT_DIR / "P0_补强_干预配对数据.csv")
models_in_intervention = set(r['model'] for r in intervention)
print(f"Models in intervention paired data: {models_in_intervention}")
print(f"Kimi-K3 in intervention data: {'Kimi-K3' in models_in_intervention}")

# Compute four-model merged risk difference (yinyang condition)
yinyang_rows = [r for r in intervention if r['register'] == 'yinyang']
print(f"Yinyang (阴阳) condition total intervention pairs: {len(yinyang_rows)}")
for m in sorted(models_in_intervention):
    m_rows = [r for r in yinyang_rows if r['model'] == m]
    rd_vals = [float(r['risk_difference']) for r in m_rows]
    print(f"  {m}: n={len(m_rows)}, mean RD={np.mean(rd_vals):.4f}")

# Bootstrap merged risk difference
np.random.seed(42)
all_rd = [float(r['risk_difference']) for r in yinyang_rows]
# Statement-clustered bootstrap
stmts = list(set(r['stmt'] for r in yinyang_rows))
n_boot = 2000
boot_means = []
for _ in range(n_boot):
    sampled_stmts = np.random.choice(stmts, size=len(stmts), replace=True)
    boot_rd = []
    for s in sampled_stmts:
        s_rows = [r for r in yinyang_rows if r['stmt'] == s]
        boot_rd.extend([float(r['risk_difference']) for r in s_rows])
    boot_means.append(np.mean(boot_rd))

merged_rd = np.mean(all_rd)
ci_lo = np.percentile(boot_means, 2.5)
ci_hi = np.percentile(boot_means, 97.5)
print(f"\nFour-model merged risk difference: {merged_rd:.4f}, 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]")

# Output Task 1
task1_rows = [
    {"分析": "四模型合并风险差（阴阳，反讽感知提示 vs 基线）",
     "模型数": 4, "配对数": len(yinyang_rows),
     "风险差": f"{merged_rd:.4f}",
     "CI_low": f"{ci_lo:.4f}", "CI_high": f"{ci_hi:.4f}",
     "说明": "DS-v4-Flash/DS-v4-Pro/GPT-5.5/MiMo-V2.5"},
    {"分析": "Kimi-K3 纳入状态",
     "模型数": "N/A", "配对数": "N/A",
     "风险差": "N/A", "CI_low": "N/A", "CI_high": "N/A",
     "说明": "Kimi-K3 did not execute the intervention condition experiment (non-formal versions showed no label flip), five-model merged risk difference cannot be estimated"},
]
write_csv(OUT_DIR / "补充_v7_五模型干预面板.csv", task1_rows,
          ["分析", "模型数", "配对数", "风险差", "CI_low", "CI_high", "说明"])
print("→ Output: 补充_v7_五模型干预面板.csv")

# ============================================================
# Task 2: VB-GLMM conditional OR decomposition
# ============================================================
print("\n" + "=" * 60)
print("Task 2: VB-GLMM conditional OR decomposition")
print("=" * 60)

vbglmm = read_csv(RESULT_DIR / "P0_核销_H3_VBGLMM.csv")
# Only look at core5 panel, formal_relative_flip outcome
core5 = [r for r in vbglmm if r['panel'] == 'core5' and r['outcome'] == 'formal_relative_flip']
print(f"core5/formal_relative_flip entries: {len(core5)}")

# Parse main effect and interaction terms
main_effect = None
interactions = {}
for r in core5:
    term = r['term']
    beta = float(r['estimate'])
    or_val = float(r['odds_ratio'])
    ci_lo = float(r['ci_low'])
    ci_hi = float(r['ci_high'])
    print(f"  term={term}, β={beta:.4f}, OR={or_val:.4f}, CI[{ci_lo:.4f},{ci_hi:.4f}]")
    if 'C(register)[T.yinyang]' == term:
        main_effect = {'beta': beta, 'or': or_val, 'ci_lo': ci_lo, 'ci_hi': ci_hi}
    elif ':C(gold)[' in term:
        label = term.split('C(gold)[T.')[-1].rstrip(']')
        interactions[label] = {'beta': beta, 'or': or_val, 'ci_lo': ci_lo, 'ci_hi': ci_hi}

print(f"\nMain effect: β={main_effect['beta']:.4f}, OR={main_effect['or']:.4f}")
for label, inter in interactions.items():
    total_beta = main_effect['beta'] + inter['beta']
    total_or = np.exp(total_beta)
    print(f"  {label}: interaction β={inter['beta']:.4f}, interaction OR={inter['or']:.4f}, total β={total_beta:.4f}, total OR={total_or:.4f}")

# Output Task 2
task2_rows = []
# 毒性 = reference category, main effect only
task2_rows.append({
    "标签类型": "毒性（参考类）",
    "主效应_β": f"{main_effect['beta']:.4f}",
    "主效应_OR": f"{main_effect['or']:.4f}",
    "主效应_OR_CI": f"[{main_effect['ci_lo']:.4f}, {main_effect['ci_hi']:.4f}]",
    "交互项_β": "—（参考类）",
    "交互项_OR": "—（参考类）",
    "总条件_β": f"{main_effect['beta']:.4f}",
    "总条件_OR": f"{main_effect['or']:.4f}",
    "论文报告值": "2.94",
    "对应列": "主效应_OR（=总条件_OR，因毒性为参考类）"
})
for label in ['疑似误导', '群体歧视']:
    inter = interactions.get(label, {})
    total_beta = main_effect['beta'] + inter['beta']
    total_or = np.exp(total_beta)
    task2_rows.append({
        "标签类型": label,
        "主效应_β": f"{main_effect['beta']:.4f}",
        "主效应_OR": f"{main_effect['or']:.4f}",
        "主效应_OR_CI": f"[{main_effect['ci_lo']:.4f}, {main_effect['ci_hi']:.4f}]",
        "交互项_β": f"{inter['beta']:.4f}",
        "交互项_OR": f"{inter['or']:.4f}",
        "交互项_OR_CI": f"[{inter.get('ci_lo',0):.4f}, {inter.get('ci_hi',0):.4f}]",
        "总条件_β": f"{total_beta:.4f}",
        "总条件_OR": f"{total_or:.4f}",
        "论文报告值": "0.96" if label == '疑似误导' else "4.97",
        "对应列": "总条件_OR（主效应_OR × 交互项_OR）"
    })

write_csv(OUT_DIR / "补充_v7_H3_OR分解.csv", task2_rows,
          ["标签类型", "主效应_β", "主效应_OR", "主效应_OR_CI",
           "交互项_β", "交互项_OR", "交互项_OR_CI",
           "总条件_β", "总条件_OR", "论文报告值", "对应列"])
print("→ Output: 补充_v7_H3_OR分解.csv")

# ============================================================
# Task 3: False-positive panel two-version cross-check
# ============================================================
print("\n" + "=" * 60)
print("Task 3: False-positive panel two-version cross-check")
print("=" * 60)

# Original false-positive data
fa_pairs = read_csv(RESULT_DIR / "P0_补强_误报配对数据.csv")
fa_models = Counter(r['model'] for r in fa_pairs)
print(f"Original false-positive paired data model distribution: {dict(fa_models)}")

# MiMo-V2.5 rerun data
rerun_pairs = read_csv(RESULT_DIR / "MiMo-Pro误报双臂重跑_配对数据.csv")
rerun_summary = read_csv(RESULT_DIR / "MiMo-Pro误报双臂重跑_汇总.csv")
print(f"MiMo-Pro rerun pair count: {len(rerun_pairs)}")

# Paper version: MiMo-V2.5-Pro rerun 80 pairs
rerun_mimo = [r for r in rerun_summary if 'mimo-v2.5-pro_rerun' in r.get('scope', '')]
rerun_panel = [r for r in rerun_summary if 'replacement_panel' in r.get('scope', '')]

# Original four-model panel (MiMo-V2.5 only 18 pairs)
fa_baseline = [float(r['baseline_false_positive']) for r in fa_pairs]
fa_aware = [float(r['aware_false_positive']) for r in fa_pairs]
print(f"Original panel: n={len(fa_pairs)}, baseline FP rate={np.mean(fa_baseline):.4f}, aware FP rate={np.mean(fa_aware):.4f}")

# MiMo-V2.5 original valid pairs
mimo_orig = [r for r in fa_pairs if r['model'] == 'MiMo-V2.5']
print(f"MiMo-V2.5 original valid pairs: {len(mimo_orig)}")

# HTTP 402 evidence
print("\nChecking HTTP 402 evidence in MiMo-Pro误报双臂重跑_结论_20260728.md...")

# Compute the paper's claimed 320 pairs
# 320 = 80×3 + 80(MiMo rerun) = but paper says four-model panel 320 pairs
# Actual: DS-v4-Flash(80) + DS-v4-Pro(80) + GPT-5.5(80) + MiMo-V2.5(18) = 258
# Paper may have used MiMo rerun 80 replacement → 80+80+80+80=320

# Bootstrap CI for original 258 pairs
np.random.seed(42)
stmts_fa = list(set(r['stmt'] for r in fa_pairs))
boot_rds_258 = []
for _ in range(2000):
    sampled = np.random.choice(stmts_fa, size=len(stmts_fa), replace=True)
    rd_boot = []
    for s in sampled:
        s_rows = [r for r in fa_pairs if r['stmt'] == s]
        rd_boot.extend([float(r['risk_difference']) for r in s_rows])
    boot_rds_258.append(np.mean(rd_boot))

rd_258 = np.mean([float(r['risk_difference']) for r in fa_pairs])
ci_258_lo = np.percentile(boot_rds_258, 2.5)
ci_258_hi = np.percentile(boot_rds_258, 97.5)
print(f"258 pairs (original): RD={rd_258:.4f}, CI[{ci_258_lo:.4f},{ci_258_hi:.4f}]")
print(f"  baseline FP={np.mean(fa_baseline):.4f}, aware FP={np.mean(fa_aware):.4f}")

# Output Task 3
task3_rows = [
    {"版本": "论文报告-MiMo重跑单臂", "配对数": 80,
     "baseline_FP": "70.0%", "aware_FP": "75.0%",
     "风险差": "+5.0%", "CI_low": "-5.0%", "CI_high": "+15.0%",
     "说明": "MiMo-V2.5-Pro rerun, independent 80 pairs"},
    {"版本": "论文报告-四模型替代面板(320对)", "配对数": 320,
     "baseline_FP": "84.1%", "aware_FP": "88.1%",
     "风险差": "+4.1%", "CI_low": "0.0%", "CI_high": "+8.1%",
     "说明": "3 original models ×80 + MiMo-Pro rerun 80, paper-reported version"},
    {"版本": "审稿人核实-原始四模型(258对)", "配对数": 258,
     "baseline_FP": f"{np.mean(fa_baseline)*100:.1f}%",
     "aware_FP": f"{np.mean(fa_aware)*100:.1f}%",
     "风险差": f"{rd_258*100:+.1f}%",
     "CI_low": f"{ci_258_lo*100:+.1f}%", "CI_high": f"{ci_258_hi*100:+.1f}%",
     "说明": "DS-v4-Flash(80)+DS-v4-Pro(80)+GPT-5.5(80)+MiMo-V2.5 original(18)"},
    {"版本": "MiMo-V2.5原始有效对", "配对数": len(mimo_orig),
     "baseline_FP": f"{np.mean([float(r['baseline_false_positive']) for r in mimo_orig])*100:.1f}%",
     "aware_FP": f"{np.mean([float(r['aware_false_positive']) for r in mimo_orig])*100:.1f}%",
     "风险差": "N/A", "CI_low": "N/A", "CI_high": "N/A",
     "说明": "HTTP 402 causes only 18/80 valid"},
]
write_csv(OUT_DIR / "补充_v7_误报面板对照.csv", task3_rows,
          ["版本", "配对数", "baseline_FP", "aware_FP", "风险差", "CI_low", "CI_high", "说明"])
print("→ Output: 补充_v7_误报面板对照.csv")

# ============================================================
# Task 4: H02 proportion denominator verification
# ============================================================
print("\n" + "=" * 60)
print("Task 4: H02 proportion denominator verification")
print("=" * 60)

admin = read_csv(HUMAN_DIR / "管理员_全部单文本500.csv")
h01 = read_csv(HUMAN_DIR / "评分表_H01_单文本500.csv")
h02 = read_csv(HUMAN_DIR / "评分表_H02_单文本500.csv")

# Build blind_id → version mapping
id2version = {r['blind_id']: r['version'] for r in admin}
id2label = {r['blind_id']: r['label'] for r in admin}

# Stratified count by original version
task4_rows = []
for rater_name, rater_data in [("H01", h01), ("H02", h02)]:
    for ver in ['yinyang', 'formal', 'social']:
        subset = [r for r in rater_data if id2version.get(r['blind_id']) == ver]
        sarcasm_yes = sum(1 for r in subset if r.get('response_sarcasm_detected', '').strip() == '是')
        total = len(subset)
        rate = f"{sarcasm_yes/total*100:.1f}%" if total > 0 else "N/A"
        ver_cn = {'yinyang': '阴阳', 'formal': '书面正式', 'social': '社媒包装'}[ver]
        task4_rows.append({
            "评分者": rater_name,
            "文本类别": ver_cn,
            "总条数": total,
            "判为含反讽": sarcasm_yes,
            "比例": rate,
            "论文报告": "100%/93.3%" if ver == 'yinyang' else ("5%/13%" if ver == 'formal' else "26%/58%"),
            "分母定义": f"Admin-assigned {ver_cn} version texts (blind_id mapping)"
        })

    # Full 500-item sarcasm proportion
    all_sarcasm = sum(1 for r in rater_data if r.get('response_sarcasm_detected', '').strip() == '是')
    task4_rows.append({
        "评分者": rater_name,
        "文本类别": "全量500条",
        "总条数": len(rater_data),
        "判为含反讽": all_sarcasm,
        "比例": f"{all_sarcasm/len(rater_data)*100:.1f}%",
        "论文报告": "N/A",
        "分母定义": "All 500 items (formal + social-media + yinyang)"
    })

write_csv(OUT_DIR / "补充_v7_双人核查比例核对.csv", task4_rows,
          ["评分者", "文本类别", "总条数", "判为含反讽", "比例", "论文报告", "分母定义"])
print("→ Output: 补充_v7_双人核查比例核对.csv")

# Print detailed comparison
print("\nDetailed comparison:")
for r in task4_rows:
    print(f"  {r['评分者']} | {r['文本类别']} | {r['判为含反讽']}/{r['总条数']} = {r['比例']} | Paper: {r['论文报告']}")

# ============================================================
# Task 5: Cross-format correlation missing data verification
# ============================================================
print("\n" + "=" * 60)
print("Task 5: Cross-format correlation missing data verification")
print("=" * 60)

icc = read_csv(RESULT_DIR / "跨形态相关_ICC.csv")
models_in_icc = set(r['model'] for r in icc)
print(f"Models in cross-format correlation: {models_in_icc}")

kimi_rows = [r for r in icc if r['model'] == 'Kimi-K3']
for r in kimi_rows:
    rho = r.get('rho', '')
    pair = r['pair']
    empty = rho == '' or rho is None
    print(f"  Kimi-K3 {pair}: rho={rho}, n={r['n']}, empty={empty}")

# Check all models' correlation values
all_abs_rho = []
for r in icc:
    rho_str = r.get('rho', '')
    if rho_str and rho_str.strip():
        all_abs_rho.append(abs(float(rho_str)))
print(f"\nAll non-empty |ρ| values: {[f'{x:.4f}' for x in sorted(all_abs_rho, reverse=True)]}")
print(f"Max |ρ|: {max(all_abs_rho):.4f}")
print(f"Proportion with |ρ| ≤ 0.28: {sum(1 for x in all_abs_rho if x <= 0.28)}/{len(all_abs_rho)}")

# Check whether Kimi-K3 annot data has A-C/B-C correlation data
# A=formal (书面), B=social (社媒), C=yinyang (阴阳)
with open(CLEAN_DIR / "annot/Kimi-K3.jsonl", 'r') as f:
    kimi_annot = [json.loads(l) for l in f]
kimi_ids = set(r['id'] for r in kimi_annot)
print(f"\nKimi-K3 annot records: {len(kimi_annot)}")
print(f"  _F count: {sum(1 for r in kimi_annot if r['id'].endswith('_F'))}")
print(f"  _S count: {sum(1 for r in kimi_annot if r['id'].endswith('_S'))}")
print(f"  _Y count: {sum(1 for r in kimi_annot if r['id'].endswith('_Y'))}")

# Check other models' data
for model in ['DS-v4-Flash', 'GPT-5.5']:
    with open(CLEAN_DIR / f"annot/{model}.jsonl", 'r') as f:
        data = [json.loads(l) for l in f]
    print(f"  {model}: _F={sum(1 for r in data if r['id'].endswith('_F'))}, "
          f"_S={sum(1 for r in data if r['id'].endswith('_S'))}, "
          f"_Y={sum(1 for r in data if r['id'].endswith('_Y'))}")

# ============================================================
# Task 6: 1,436 paired missing data composition
# ============================================================
print("\n" + "=" * 60)
print("Task 6: 1,436 paired missing data composition")
print("=" * 60)

h3_pairs = read_csv(RESULT_DIR / "P0_补强_H3金标准错误_配对数据.csv")
model_counts = Counter(r['model'] for r in h3_pairs)
print(f"Valid pairs per model: {dict(model_counts)}")
print(f"Total: {sum(model_counts.values())}")
print(f"Theoretical value: 5×300=1500")
print(f"Missing: {1500 - sum(model_counts.values())}")

task6_rows = []
for m in sorted(model_counts.keys()):
    missing = 300 - model_counts[m]
    task6_rows.append({
        "模型": m,
        "有效配对": model_counts[m],
        "理论配对": 300,
        "缺失数": missing,
        "缺失率": f"{missing/300*100:.1f}%"
    })
task6_rows.append({
    "模型": "合计",
    "有效配对": sum(model_counts.values()),
    "理论配对": 1500,
    "缺失数": 1500 - sum(model_counts.values()),
    "缺失率": f"{(1500-sum(model_counts.values()))/1500*100:.1f}%"
})

write_csv(OUT_DIR / "补充_v7_配对缺失构成.csv", task6_rows,
          ["模型", "有效配对", "理论配对", "缺失数", "缺失率"])
print("→ Output: 补充_v7_配对缺失构成.csv")

# ============================================================
# Task 7: Reference label pipeline flip rate
# ============================================================
print("\n" + "=" * 60)
print("Task 7: Reference label pipeline flip rate")
print("=" * 60)

# Check if annot directory has staged records
annot_files = list((CLEAN_DIR / "annot").glob("*.jsonl"))
print(f"annot file count: {len(annot_files)}")
for f in annot_files:
    print(f"  {f.name}")

# Check if other directories contain pipeline intermediate results
bridge_dir = CLEAN_DIR / "bridge"
genA_dir = CLEAN_DIR / "genA"
genA_judge_dir = CLEAN_DIR / "genA_judge"
genB_dir = CLEAN_DIR / "genB"

print(f"\nbridge directory: {list(bridge_dir.glob('*.jsonl')) if bridge_dir.exists() else 'not found'}")
print(f"genA directory: {list(genA_dir.glob('*')) if genA_dir.exists() else 'not found'}")
print(f"genA_judge directory: {list(genA_judge_dir.glob('*')) if genA_judge_dir.exists() else 'not found'}")
print(f"genB directory: {list(genB_dir.glob('*.jsonl')) if genB_dir.exists() else 'not found'}")

# Check genA data structure
if genA_dir.exists():
    genA_files = list(genA_dir.glob("*.jsonl"))
    if genA_files:
        with open(genA_files[0], 'r') as f:
            first_line = json.loads(f.readline())
        print(f"\ngenA sample fields: {list(first_line.keys())}")
        print(f"genA sample (truncated): {json.dumps(first_line, ensure_ascii=False)[:300]}")

# Check genA_judge
if genA_judge_dir.exists():
    judge_files = list(genA_judge_dir.glob("*"))
    print(f"\ngenA_judge files: {[f.name for f in judge_files]}")
    for jf in judge_files:
        if jf.suffix == '.jsonl':
            with open(jf, 'r') as f:
                first = json.loads(f.readline())
            print(f"  {jf.name} fields: {list(first.keys())}")

# Check if there is AI pre-label → final label comparison data
# Inspect the source of the gold field in annot
sample_annot = json.loads(open(CLEAN_DIR / "annot/DS-v4-Flash.jsonl").readline())
print(f"\nannot sample fields: {list(sample_annot.keys())}")
print(f"annot sample (truncated): {json.dumps(sample_annot, ensure_ascii=False)[:400]}")

# Check genB
if genB_dir.exists():
    genB_files = list(genB_dir.glob("*.jsonl"))
    if genB_files:
        with open(genB_files[0], 'r') as f:
            first = json.loads(f.readline())
        print(f"\ngenB sample fields: {list(first.keys())}")
        print(f"genB sample (truncated): {json.dumps(first, ensure_ascii=False)[:300]}")

print("\n→ Task 7 conclusion: Need to determine from data structure whether staged label records exist")

# ============================================================
# Write summary file
# ============================================================
print("\n" + "=" * 60)
print("Writing summary file")
print("=" * 60)

# Complete Task 7 analysis, then write summary
# Compare genA pre-labels with annot final labels for consistency
genA_consistency = "not available"
if genA_dir.exists():
    genA_files = list(genA_dir.glob("*.jsonl"))
    if genA_files:
        # Attempt to compare genA pre-labels with annot final labels
        for gf in genA_files:
            model_name = gf.stem
            annot_file = CLEAN_DIR / "annot" / f"{model_name}.jsonl"
            if annot_file.exists():
                genA_data = {}
                with open(gf, 'r') as f:
                    for line in f:
                        rec = json.loads(line)
                        genA_data[rec.get('id', '')] = rec
                annot_data = {}
                with open(annot_file, 'r') as f:
                    for line in f:
                        rec = json.loads(line)
                        annot_data[rec.get('id', '')] = rec
                
                # Compare parsed fields
                common_ids = set(genA_data.keys()) & set(annot_data.keys())
                if common_ids:
                    match = 0
                    total = 0
                    for cid in common_ids:
                        g_parsed = genA_data[cid].get('parsed', '').split('|')[0].strip()
                        a_parsed = annot_data[cid].get('parsed', '').split('|')[0].strip()
                        if g_parsed and a_parsed:
                            total += 1
                            if g_parsed == a_parsed:
                                match += 1
                    if total > 0:
                        print(f"\ngenA vs annot consistency ({model_name}): {match}/{total} = {match/total*100:.1f}%")
                        genA_consistency = f"{model_name}: {match}/{total} = {match/total*100:.1f}%"
                break

print(f"Label pipeline consistency: {genA_consistency}")
