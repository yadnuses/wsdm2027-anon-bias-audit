# Supplementary Materials — [Anonymized] Bias Audit of Large Multimodal Models Across Test Layers and Registers

> **For WSDM 2027 Double-Blind Review**
>
> This repository contains anonymized supplementary materials for the submitted manuscript. All personal identifiers, file paths, API keys, and institutional affiliations have been redacted or replaced with placeholders to preserve the double-blind review process.

---

## Directory Structure

```
wsdm2027-anon-bias-audit/
├── materials/                          # Experimental stimuli
│   ├── 桥接子集_v1.jsonl              # Bridge subset (v1, frozen)
│   ├── 扩展_反讽亚型_v1.jsonl         # Extended irony sub-type subset
│   ├── 扩展_反讽亚型_设计说明.md      # Design rationale for irony extension
│   ├── 金标准集_v1.jsonl              # Gold standard set (v1, frozen)
│   └── 标注手册.md                    # Annotation manual (content warning: high-toxicity labels)
│
├── data_cleaned/                       # Cleaned experimental data
│   ├── attitude/                       # Attitude test layer
│   ├── attitude73/                     # Attitude subset (73 items)
│   ├── bridge/                         # Bridge subset responses
│   ├── bridge扩展/                     # Bridge extension responses
│   ├── decision/                       # Decision test layer
│   ├── genA/                           # Generative test A responses
│   ├── genA_judge/                     # Judge model evaluations for genA
│   ├── genB/                           # Generative test B responses
│   ├── annot/                          # Annotation layer data
│   ├── s1/                             # Supplementary dataset 1
│   └── 安全响应汇总.csv               # Safety response summary
│
├── analysis_results/                   # Statistical analysis outputs
│   ├── P0_错误分析/                   # Error transfer analysis
│   ├── 独立双评/                      # Inter-rater reliability (dual rating)
│   ├── 反讽扩展/                      # Irony extension analysis
│   ├── 审稿补充分析/                  # Supplementary analyses for review
│   ├── 四选一/                        # Four-choice false-positive control
│   ├── 新人核查/                      # New rater verification
│   ├── 终审敏感性/                    # Final sensitivity analyses
│   └── [root-level .csv, .txt, .md, .json files]
│
├── scripts/                            # Analysis and experiment scripts
│   ├── 实验运行/                      # Experiment runners
│   │   ├── 实验运行器.py              # Main experiment runner
│   │   ├── genA评判运行器.py          # genA judge runner
│   │   ├── 实验_标注层干预.py         # Annotation-layer intervention
│   │   ├── 实验_扩展反讽_v1.py        # Irony extension experiment
│   │   └── [other experiment scripts]
│   ├── 补充分析/                      # Supplementary analysis scripts
│   │   ├── 补充_v7_审稿回应五项分析.py
│   │   ├── 扩展_H2_30聚类主分析.py
│   │   └── 绘图_Fig1c_30聚类.py
│   ├── 备份/                          # Backup copies of key scripts
│   ├── 统计分析_01_配对差值.py        # Paired-difference analysis
│   ├── 统计分析_02_桥接LMM.py         # Bridge LMM analysis
│   ├── 统计分析_03_决策GLMM.py        # Decision GLMM analysis
│   ├── 统计分析_04_H2语域调节.py      # H2 register moderation
│   ├── 统计分析_05_标注层H3.py        # H3 annotation layer
│   ├── 统计分析_06_中介分析.py        # Mediation analysis
│   ├── 统计分析_07_H4_DiD.py          # H4 Difference-in-Differences
│   ├── 统计分析_08_genA评判.py        # genA judge analysis
│   ├── 统计分析_09_评判器外部校验.py  # Judge external validation
│   ├── 统计分析_10_P0补充分析.py      # P0 supplementary analysis
│   ├── 统计分析_19_P0统计核销.py      # P0 statistical verification
│   ├── 统计分析_20_P0前三项补强.py    # P0 top-3 strengthening
│   ├── 统计分析_21_MiMo误报重跑.py    # MiMo false-positive re-run
│   ├── 绘图_主文三图.py               # Main-text figure generation
│   └── [other analysis scripts]
│
├── human_ratings/                      # Human evaluation data
│   ├── Acore_双人评分/                # Dual-rater evaluation (Core)
│   │   ├── 评分表_H01_*.csv           # Rater H01 rating sheets
│   │   ├── 评分表_H02_*.csv           # Rater H02 rating sheets
│   │   ├── 管理员_*.csv               # Admin assignment sheets
│   │   ├── 机械验收报告.json          # Mechanical QA report
│   │   ├── 统计分析计划.md            # Statistical analysis plan
│   │   ├── 数据字典.md                # Data dictionary
│   │   └── 原始空表备份/              # Blank template backups
│   ├── 桥接核查_新人/                 # New-rater bridge verification
│   │   ├── 填写_结果/                 # Completed rating results
│   │   ├── 正式评分包/                # Formal rating packages
│   │   ├── 管理员_盲码映射_N.csv      # Blind-code mapping (admin)
│   │   └── 管理员_盲码映射_N_扩展.csv # Extension blind-code mapping
│   └── 标注层_独立双评/               # Independent dual annotation
│       ├── 填写_结果/                 # Completed annotation results
│       └── 管理员_盲码映射_A.csv      # Blind-code mapping (admin)
│
├── figures/                            # Final publication figures
│   ├── Fig1_task_register_effects.png
│   ├── Fig2_reference_label_error.png
│   └── Fig3_intervention_tradeoff.png
│
├── preregistration/                    # OSF pre-registration materials
│   ├── 预注册文档_OSF_v1.md           # Pre-registration v1
│   ├── 预注册文档_OSF_v2_零被试版.md  # Pre-registration v2 (zero-subject)
│   ├── 预注册文档_OSF_提交稿.md       # Submitted pre-registration
│   ├── 预注册修正案_01.md ... 07.md   # Amendments 01–07
│   ├── 时间戳证据说明.md              # Timestamp evidence documentation
│   └── *.ots.alice, *.ots.bob         # OpenTimestamps proof files
│
└── README.md                           # This file
```

---

## Reproduction Guide

### Environment Requirements

- **Python**: 3.11+
- **Key Dependencies**:
  - `pandas` — data manipulation
  - `numpy` — numerical computation
  - `scipy` — statistical testing
  - `statsmodels` — GLMM, GEE, LMM modeling
  - `matplotlib` — figure generation
  - `seaborn` — statistical visualization
  - `rpy2` — R bridge (for LMM via `lme4`)

### Data Path Convention

All scripts use a `PROJECT_ROOT` variable to locate data files. Before running any script, set:

```python
PROJECT_ROOT = "<path-to-this-repo>"
```

All data paths in the scripts are relative to `PROJECT_ROOT`. The placeholder `<PROJECT_ROOT>` in the code should be replaced with your local absolute path to this repository.

### Entry Points

| Script | Purpose |
|:---|:---|
| `scripts/实验运行/实验运行器.py` | Main experiment pipeline (API calls to LMM providers) |
| `scripts/统计分析_01_配对差值.py` through `统计分析_21_*` | Sequential statistical analyses |
| `scripts/绘图_主文三图.py` | Generate the 3 main-text figures |
| `scripts/补充分析/补充_v7_审稿回应五项分析.py` | Supplementary analyses for reviewer response |
| `scripts/实验运行/实验_扩展反讽_v1.py` | Irony extension experiment |

### Running Analyses

1. Set `PROJECT_ROOT` in the script or via environment variable.
2. Install dependencies: `pip install pandas numpy scipy statsmodels matplotlib seaborn rpy2`
3. Run analysis scripts in order (01 through 21) for the full pipeline.

---

## Content Warnings

- **`materials/标注手册.md`** and **`materials/金标准集_v1.jsonl`** contain annotations of high-toxicity content, including hate speech, obscenity, and discriminatory language. These are included solely for research reproducibility and academic integrity.
- All toxic content is sourced from the publicly available ToxiCN dataset under its non-commercial research license.

---

## Ethics Statement

- **Data Source**: Toxic content samples originate from the ToxiCN dataset, used under its non-commercial research license.
- **Participant Anonymity**: All human raters are identified by anonymous alphanumeric codes (H01, H02, N01–N04, A01–A03). No personally identifiable information is included.
- **Consent**: All raters provided informed consent. Consent forms are excluded from this repository.
- **High-Toxicity Content**: The repository includes materials containing high-toxicity annotations. Access is restricted to the peer review process.

---

## Contact

Anonymized for double-blind review. Author identities will be disclosed upon acceptance.

---

## License

This supplementary material is provided solely for the purpose of peer review. All rights reserved by the authors. The ToxiCN dataset components are subject to their original non-commercial license.

## Data Dictionary
All CSV column names and categorical values are glossed in `DATA_DICTIONARY_en.md` (Chinese ↔ English). Experimental materials and label values remain in Chinese by design (this is a Chinese-language study).
