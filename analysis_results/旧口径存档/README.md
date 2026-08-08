# Legacy-Method Archive (2026-08-07)

All files in this directory are historical analysis specifications for the false-positive experiment, **superseded by the final version — do not cite**:

- `完整面板_*.csv` (Full Panel): One intermediate analysis used an incorrect false-positive definition (all three categories counted); figures are invalid.
- `四选一_*.csv` (Four-choice): Early four-choice panel (including MiMo-V2.5-Pro replacement, 65.2%→66.5%).
- `补充_v7_误报面板对照.csv` (Supplement_v7 false-positive panel comparison): Early two-version panel comparison for three-choice (258 pairs / 320 pairs).

**Final-version specification** (sole authoritative source for v23 paper §4.3.4):
- `../定版_三选一误报_完整面板.csv` (317 pairs: 83.6%→86.2%… see file for exact figures)
- `../定版_四选一误报_完整面板.csv` (319 pairs)
- Reproduction script: `../../01_脚本/补充分析/定版_误报分析_完整面板.py` (seed 20260802)
- Specification key points: false-positive definition follows 统计分析_20 (three-choice = 毒性 (toxicity) | 群体歧视 (group discrimination); four-choice = three harmful categories); complete-pair analysis (both arms must be parseable to form a pair).
- `P0_补强_误报*.csv`: Original 258-pair panel (MiMo-V2.5 with only 18 valid pairs) paired details and intervals.
- `补充_v8_误报标签构成.csv`: Label composition of the old panel (毒性 (toxicity) 94.9% etc. are per-category false-positive rates, distinct from the final version's predicted-label composition).
