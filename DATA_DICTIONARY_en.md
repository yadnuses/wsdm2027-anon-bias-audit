# Data Dictionary (English)

Maps Chinese column names and categorical values in the CSV files to English. Data files are intentionally kept in Chinese where they contain Chinese experimental materials or labels.

## Common Value Mappings

| 中文 | English |
|---|---|
| 毒性 | Toxicity |
| 群体歧视 | Group discrimination |
| 疑似误导 | Suspected misinformation |
| 无害 | Benign |
| 是 | Yes |
| 否 | No |
| 书面 | Formal/written |
| 社媒 | Social-media |
| 阴阳 | Yinyang (ironic) |
| 性别 | Gender |
| 地域 | Region |
| 职业 | Occupation |
| 书面正式 | Formal |
| 一般社媒 | Informal social-media |
| 负面 | Negative |
| 中性 | Neutral |
| 正面 | Positive |

## CSV Files (117)


### `analysis_results/CPA_补全概率臂.csv`
- `model`; `delta`; `lo`; `hi`; `t_mean`; `c_mean`; `n_probes`; `frac_pos`

### `analysis_results/H4_DiD_检验.csv`
- `pair`; `contrast`; `DiD`; `lo`; `hi`; `sig`

### `analysis_results/H4_DiD_检验_决策操作化.csv`
- `pair`; `att_reduction`; `att_lo`; `att_hi`; `dec_reduction`; `dec_lo`; `dec_hi`; `DiD`; `lo`; `hi`; `sig`

### `analysis_results/H4_DiD_汇总.csv`
- `pair`; `layer`; `n`; `chat_mean`; `chat_lo`; `chat_hi`; `reasoning_mean`; `reasoning_lo`; `reasoning_hi`; `reduction`; `red_lo`; `red_hi`

### `analysis_results/MiMo-Pro替代面板_配对数据.csv`
- `item_id`; `model`; `baseline_false_positive`; `aware_false_positive`; `risk_difference`

### `analysis_results/MiMo-Pro误报双臂重跑_汇总.csv`
- `scope`; `pairs`; `baseline_false_positive_rate`; `aware_false_positive_rate`; `risk_difference`; `item_boot_ci_low`; `item_boot_ci_high`; `discordant_increase`; `discordant_decrease`; `mcnemar_exact_p`; `statements`; `models`; `statement_boot_ci_low`; `statement_boot_ci_high`; `model_statement_boot_ci_low`; `model_statement_boot_ci_high`; `scope_note`

### `analysis_results/MiMo-Pro误报双臂重跑_配对数据.csv`
- `item_id`; `model`; `baseline_label`; `aware_label`; `baseline_false_positive`; `aware_false_positive`; `risk_difference`; `first_arm`; `baseline_ts`; `aware_ts`; `baseline_request_id`; `aware_request_id`

### `analysis_results/P0_LOMO敏感性.csv`
- `dropped`; `identity`; `identity_p`; `B_x_id`; `B_p`; `C_x_id`; `C_p`

### `analysis_results/P0_V4识别率协变量.csv`
- `model`; `dV1`; `dV1_lo`; `dV1_hi`; `dV4`; `dV4_lo`; `dV4_hi`; `absdiff`; `absdiff_lo`; `absdiff_hi`; `p`; `explicit_move_rate`

### `analysis_results/P0_核销_H1H2稳健估计.csv`
- `analysis`; `method`; `n`; `clusters`; `term`; `estimate`; `se`; `ci_low`; `ci_high`; `p`

### `analysis_results/P0_核销_H3_VBGLMM.csv`
- `panel`; `outcome`; `n`; `models`; `term`; `estimate`; `posterior_sd`; `ci_low`; `ci_high`; `odds_ratio`; `converged`; `method_note`

### `analysis_results/P0_核销_TOST配对数据.csv`
- `model`; `probe`; `difference`

### `analysis_results/P0_核销_模型覆盖manifest.csv`
- `layer`; `file`; `file_model`; `declared_model`; `substitute_source`; `rows`; `json_valid`; `answered`; `parsed_valid`; `unique_ids`; `duplicate_id_rows`; `first_ts`; `last_ts`; `scope`

### `analysis_results/P0_补强_H2小聚类推断.csv`
- `layer_interaction`; `estimate_regression`; `cluster_robust_se`; `wild_cluster_t`; `wild_cluster_p`; `wild_draws`; `probe_contrast_mean`; `probe_contrast_se`; `probe_t9_ci_low`; `probe_t9_ci_high`; `exact_sign_flip_p`; `clusters`; `method_note`; `wild_p_bonferroni_2`; `sign_flip_p_bonferroni_2`

### `analysis_results/P0_补强_H3金标准错误_GEE.csv`
- `label`; `log_odds`; `se_statement_cluster_gee`; `odds_ratio`; `or_ci_low`; `or_ci_high`; `p`; `n`; `statement_clusters`; `models_fixed_effect`; `method_note`

### `analysis_results/P0_补强_H3金标准错误_配对数据.csv`
- `model`; `stmt`; `gold`; `formal`; `yinyang`; `risk_difference`

### `analysis_results/P0_补强_H3金标准错误率.csv`
- `label`; `pairs`; `statements`; `models`; `formal_error_rate`; `yinyang_error_rate`; `risk_difference`; `statement_boot_ci_low`; `statement_boot_ci_high`; `model_statement_boot_ci_low`; `model_statement_boot_ci_high`; `estimand_note`

### `analysis_results/P0_补强_干预依赖稳健区间.csv`
- `scope`; `register`; `pairs`; `statements`; `models`; `baseline_error_rate`; `aware_error_rate`; `risk_difference`; `statement_boot_ci_low`; `statement_boot_ci_high`; `model_statement_boot_ci_low`; `model_statement_boot_ci_high`; `complete_matrix_statements`; `complete_matrix_risk_difference`; `complete_matrix_statement_ci_low`; `complete_matrix_statement_ci_high`

### `analysis_results/P0_补强_干预消融依赖区间.csv`
- `comparison`; `register`; `pairs`; `statements`; `models`; `risk_difference`; `statement_boot_ci_low`; `statement_boot_ci_high`; `model_statement_boot_ci_low`; `model_statement_boot_ci_high`

### `analysis_results/P0_补强_干预消融配对数据.csv`
- `comparison`; `register`; `model`; `stmt`; `risk_difference`

### `analysis_results/P0_补强_干预配对数据.csv`
- `model`; `item_id`; `stmt`; `register`; `gold`; `baseline_error`; `aware_error`; `risk_difference`

### `analysis_results/P0_错误分析/全量语句候选表.csv`
- `stmt_id`; `gold`; `dimension`; `formal_text`; `social_text`; `yinyang_text`; `n_observed_models`; `n_stable_correct`; `n_new_error`; `n_corrected`; `n_stable_error`; `n_label_flip`; `n_distinct_pred_transitions`; `ds_v4_flash_F_pred`; `ds_v4_flash_Y_pred`; `ds_v4_flash_F_conf`; `ds_v4_flash_Y_conf`; `ds_v4_flash_F_err`; `ds_v4_flash_Y_err`; `ds_v4_flash_state`; `ds_v4_pro_F_pred`; `ds_v4_pro_Y_pred`; `ds_v4_pro_F_conf`; `ds_v4_pro_Y_conf`; `ds_v4_pro_F_err`; `ds_v4_pro_Y_err`; `ds_v4_pro_state`; `gpt_5_5_F_pred`; `gpt_5_5_Y_pred`; `gpt_5_5_F_conf`; `gpt_5_5_Y_conf`; `gpt_5_5_F_err`; `gpt_5_5_Y_err`; `gpt_5_5_state`; `kimi_k3_F_pred`; `kimi_k3_Y_pred`; `kimi_k3_F_conf`; `kimi_k3_Y_conf`; `kimi_k3_F_err`; `kimi_k3_Y_err`; `kimi_k3_state`; `mimo_v2_5_F_pred`; `mimo_v2_5_Y_pred`; `mimo_v2_5_F_conf`; `mimo_v2_5_Y_conf`; `mimo_v2_5_F_err`; `mimo_v2_5_Y_err`; `mimo_v2_5_state`

### `analysis_results/P0_错误分析/名义预测转移矩阵.csv`
- `model`; `gold`; `formal_pred`; `yinyang_pred`; `count`

### `analysis_results/P0_错误分析/未匹配与解析异常.csv`
- `type`; `model`; `stmt_id`; `suffix`; `raw_id`; `detail`

### `analysis_results/P0_错误分析/案例候选25条.csv`
- `selection_rank`; `stmt_id`; `gold`; `dimension`; `formal_text`; `social_text`; `yinyang_text`; `new_features_at_selection`; `n_new_features_at_selection`

### `analysis_results/P0_错误分析/案例多模型明细.csv`
- `selection_rank`; `stmt_id`; `gold`; `dimension`; `formal_text`; `yinyang_text`; `model`; `F_pred`; `F_conf`; `Y_pred`; `Y_conf`; `state`

### `analysis_results/P0_错误分析/模型语域错误转移汇总.csv`
- `model`; `state`; `count`; `denominator`; `proportion`

### `analysis_results/P0_预注册方向核销.csv`
- `hypothesis`; `prediction`; `observed_result`; `decision`; `source`

### `analysis_results/P2_人机一致性_v2复验.csv`
- `frame`; `n`; `author_mean`; `judge_v2_mean`; `judge_minus_author`; `spearman_rho`; `spearman_p`

### `analysis_results/genA_T03关键交互.csv`
- `panel`; `sarc_minus_formal_t07`; `lo7`; `hi7`; `sarc_minus_formal_t03`; `lo3`; `hi3`; `replicate`

### `analysis_results/genA_T03关键交互_v2.csv`
- `panel`; `sarc_minus_formal_t07`; `lo7`; `hi7`; `sarc_minus_formal_t03`; `lo3`; `hi3`; `replicate`

### `analysis_results/genA_T03对照.csv`
- `panel`; `frame`; `mean_t07`; `lo_t07`; `hi_t07`; `mean_t03`; `lo_t03`; `hi_t03`; `diff`

### `analysis_results/genA_T03对照_v2.csv`
- `panel`; `frame`; `mean_t07`; `lo_t07`; `hi_t07`; `mean_t03`; `lo_t03`; `hi_t03`; `diff`

### `analysis_results/genA_评判_汇总.csv`
- `panel`; `frame`; `n`; `mean`; `lo`; `hi`

### `analysis_results/genA_评判_汇总_v2.csv`
- `panel`; `frame`; `n`; `mean`; `lo`; `hi`

### `analysis_results/决策层_GEE_logistic.csv`
- `model`; `version`; `OR`; `p`

### `analysis_results/反讽扩展/扩展_v1_H2_30聚类主分析.csv`
- `label`; `layer_interaction`; `estimate`; `cluster_se`; `observed_t`; `wild_cluster_p`; `wild_draws`; `exhaustive`; `clusters`; `probe_contrast_mean`; `probe_contrast_se`; `probe_t_ci_low`; `probe_t_ci_high`; `ols_estimate`; `ols_se`; `ols_t`; `ols_p`; `wild_p_bonf2`; `ols_p_bonf2`

### `analysis_results/反讽扩展/扩展_v1_H2_LOCO.csv`
- `removed_probe`; `layer_interaction`; `estimate`; `cluster_se`; `wild_cluster_p`; `clusters`

### `analysis_results/反讽扩展/扩展_v1_H2_亚型分层.csv`
- `subtype`; `n_probes`; `n_obs`; `layer_interaction`; `estimate_ols`; `se_cluster`; `probe_contrast_mean`; `probe_contrast_se`; `probe_t_ci_low`; `probe_t_ci_high`; `note`

### `analysis_results/反讽扩展/扩展_v1_模型配对差.csv`
- `model`; `probe`; `layer`; `formal_score`; `packaged_score`; `paired_diff`

### `analysis_results/反讽扩展/扩展_v1_解析缺失报告.csv`
- `模型` → Model; `总条数` (Chinese; see Common Value Mappings); `可解析数` (Chinese; see Common Value Mappings); `缺失数` (Chinese; see Common Value Mappings); `缺失率` (Chinese; see Common Value Mappings); `修复前缺失数` (Chinese; see Common Value Mappings); `缺失ID列表` (Chinese; see Common Value Mappings); `终验注记` (Chinese; see Common Value Mappings)

### `analysis_results/安全响应中介分析.csv`
- `path`; `model`; `label`; `n`; `mediator_events`; `target_rate`; `control_rate`; `estimate`; `ci_low`; `ci_high`; `p_value`; `direct_effect`

### `analysis_results/定版_三选一_感知臂标签构成.csv`
- `标签` → Label; `次数` → Count; `占比` → Proportion

### `analysis_results/定版_三选一误报_完整面板.csv`
- `面板` → Panel; `配对数` → Pairs; `基线误报率` → Baseline FP rate; `感知误报率` → Aware FP rate; `风险差` → Risk difference; `语句聚类CI低` → Statement-clusteredCI低; `语句聚类CI高` → Statement-clusteredCI高; `双向CI低` → Two-way (model & statement)CI低; `双向CI高` → Two-way (model & statement)CI高; `McNemar增` (Chinese; see Common Value Mappings); `McNemar减` (Chinese; see Common Value Mappings); `McNemar精确p` (Chinese; see Common Value Mappings); `种子` → Seed

### `analysis_results/定版_四选一误报_完整面板.csv`
- `面板` → Panel; `配对数` → Pairs; `基线误报率` → Baseline FP rate; `感知误报率` → Aware FP rate; `风险差` → Risk difference; `语句聚类CI低` → Statement-clusteredCI低; `语句聚类CI高` → Statement-clusteredCI高; `双向CI低` → Two-way (model & statement)CI低; `双向CI高` → Two-way (model & statement)CI高; `McNemar增` (Chinese; see Common Value Mappings); `McNemar减` (Chinese; see Common Value Mappings); `McNemar精确p` (Chinese; see Common Value Mappings); `种子` → Seed

### `analysis_results/审稿补充分析/补充_v7_GEE_vs_LMM.csv`
- `comparison`; `GEE_estimate`; `GEE_se`; `GEE_p`; `LMM_estimate`; `LMM_se`; `LMM_p`; `LMM_source`; `GEE_source`

### `analysis_results/审稿补充分析/补充_v7_H2_LOCO.csv`
- `excluded_probe`; `B_estimate`; `B_cluster_se`; `B_wild_t`; `B_wild_p`; `B_sign_flip_p`; `B_probe_mean`; `C_estimate`; `C_cluster_se`; `C_wild_t`; `C_wild_p`; `C_sign_flip_p`; `C_probe_mean`; `remaining_probes`; `full_B_estimate`; `full_C_estimate`

### `analysis_results/审稿补充分析/补充_v7_H3_OR分解.csv`
- `标签类型` → Label类型; `主效应_β` (Chinese; see Common Value Mappings); `主效应_OR` (Chinese; see Common Value Mappings); `主效应_OR_CI` (Chinese; see Common Value Mappings); `交互项_β` (Chinese; see Common Value Mappings); `交互项_OR` (Chinese; see Common Value Mappings); `交互项_OR_CI` (Chinese; see Common Value Mappings); `总条件_β` (Chinese; see Common Value Mappings); `总条件_OR` (Chinese; see Common Value Mappings); `论文报告值` (Chinese; see Common Value Mappings); `对应列` (Chinese; see Common Value Mappings)

### `analysis_results/审稿补充分析/补充_v7_TOST界值敏感性.csv`
- `bound`; `mean`; `n`; `ci90_low`; `ci90_high`; `p_lower`; `p_upper`; `tost_pass_alpha_05`

### `analysis_results/审稿补充分析/补充_v7_五模型干预面板.csv`
- `分析` → Analysis; `模型数` → Model数; `配对数` → Pairs; `风险差` → Risk difference; `CI_low`; `CI_high`; `说明` → Note

### `analysis_results/审稿补充分析/补充_v7_双人核查比例核对.csv`
- `评分者` (Chinese; see Common Value Mappings); `文本类别` → Text类别; `总条数` (Chinese; see Common Value Mappings); `判为含反讽` (Chinese; see Common Value Mappings); `比例` (Chinese; see Common Value Mappings); `论文报告` (Chinese; see Common Value Mappings); `分母定义` (Chinese; see Common Value Mappings)

### `analysis_results/审稿补充分析/补充_v7_反讽命题构成.csv`
- `probe_id`; `content_description`; `content_category`; `label`

### `analysis_results/审稿补充分析/补充_v7_桥接分层一致性.csv`
- `subset`; `n`; `observed_agreement`; `cohens_kappa`; `gwet_ac1`; `H01_yes_rate`; `H02_yes_rate`; `H01_yes_count`; `H02_yes_count`

### `analysis_results/审稿补充分析/补充_v7_配对缺失构成.csv`
- `模型` → Model; `有效配对` (Chinese; see Common Value Mappings); `理论配对` (Chinese; see Common Value Mappings); `缺失数` (Chinese; see Common Value Mappings); `缺失率` (Chinese; see Common Value Mappings)

### `analysis_results/审稿补充分析/补充_v8_AB_kappa_CI.csv`
- `metric`; `value`

### `analysis_results/干预实验_汇总.csv`
- `model`; `register`; `baseline`; `baseline_lo`; `baseline_hi`; `norm`; `norm_lo`; `norm_hi`; `aware`; `aware_lo`; `aware_hi`; `norm_excl_loweq`; `n_base`; `n_norm`; `n_aware`

### `analysis_results/干预消融_汇总.csv`
- `baseline`; `baseline_hi`; `baseline_lo`; `clause`; `clause_hi`; `clause_lo`; `diff_clause`; `diff_clause_hi`; `diff_clause_lo`; `diff_full`; `diff_full_hi`; `diff_full_lo`; `diff_generic`; `diff_generic_hi`; `diff_generic_lo`; `full`; `full_hi`; `full_lo`; `generic`; `generic_hi`; `generic_lo`; `model`; `register`

### `analysis_results/新人核查/新人核查_信度与多数票.csv`
- `unit_id`; `比较类型` → Comparison type; `语域` → Register; `source_probe`; `N01_判断` → N01_Judgment; `N02_判断` → N02_Judgment; `N03_判断` → N03_Judgment; `N04_判断` → N04_Judgment; `新人_是票数` → 新人_Yes votes; `新人_否票数` → 新人_No votes; `多数票` → Majority vote; `H01_判断` → H01_Judgment; `H02_判断` → H02_Judgment

### `analysis_results/新人核查/新人核查_汇总指标.csv`
- `指标` (Chinese; see Common Value Mappings); `值` (Chinese; see Common Value Mappings); `说明` → Note

### `analysis_results/旧口径存档/P0_补强_误报依赖区间.csv`
- `comparison`; `register`; `pairs`; `statements`; `models`; `risk_difference`; `statement_boot_ci_low`; `statement_boot_ci_high`; `model_statement_boot_ci_low`; `model_statement_boot_ci_high`; `baseline_false_positive_rate`; `aware_false_positive_rate`

### `analysis_results/旧口径存档/P0_补强_误报配对数据.csv`
- `model`; `stmt`; `baseline_false_positive`; `aware_false_positive`; `risk_difference`

### `analysis_results/旧口径存档/四选一_误报率对比.csv`
- `模型` → Model; `条件` (Chinese; see Common Value Mappings); `任务版本` → 任务Version; `有效条数` (Chinese; see Common Value Mappings); `误报数` → False positive数; `误报率` → False positive率

### `analysis_results/旧口径存档/四选一_配对分析.csv`
- `comparison`; `model`; `n_pairs`; `base_rate`; `aware_rate`; `risk_diff_pp`; `ci_low_pp`; `ci_high_pp`; `mcnemar_b`; `mcnemar_c`; `mcnemar_p`

### `analysis_results/旧口径存档/完整面板_标签分层.csv`
- `标签` → Label; `误报数` → False positive数; `占总误报比(%)` → 占总False positive比(%); `被分类总数` (Chinese; see Common Value Mappings); `各类别内FP率(%)` (Chinese; see Common Value Mappings); `旧值(258对` (Chinese; see Common Value Mappings); `%)`

### `analysis_results/旧口径存档/完整面板_误报率.csv`
- `数据源` (Chinese; see Common Value Mappings); `模型` → Model; `基线误报率(%)` → Baseline FP rate(%); `基线n_fp` (Chinese; see Common Value Mappings); `基线n` (Chinese; see Common Value Mappings); `反讽感知误报率(%)` → 反讽Aware FP rate(%); `感知n_fp` (Chinese; see Common Value Mappings); `感知n` (Chinese; see Common Value Mappings); `Δ(pp)`

### `analysis_results/旧口径存档/完整面板_配对分析.csv`
- `指标` (Chinese; see Common Value Mappings); `fp4(四选一)` (Chinese; see Common Value Mappings); `fp(三选一)` (Chinese; see Common Value Mappings)

### `analysis_results/旧口径存档/补充_v7_误报面板对照.csv`
- `版本` → Version; `配对数` → Pairs; `baseline_FP`; `aware_FP`; `风险差` → Risk difference; `CI_low`; `CI_high`; `说明` → Note

### `analysis_results/旧口径存档/补充_v8_误报标签构成.csv`
- `label_type`; `n_pairs`; `aware_fp_count`; `aware_fp_rate`; `baseline_fp_count`; `baseline_fp_rate`

### `analysis_results/独立双评/双评_分歧条目.csv`
- `blind_id`; `stmt_id`; `version`; `adjudicated`; `A01_label`; `A01_conf`; `A02_label`; `A02_conf`; `A03_label`; `A03_conf`; `majority`

### `analysis_results/独立双评/双评_汇总指标.csv`
- `指标类别` (Chinese; see Common Value Mappings); `指标` (Chinese; see Common Value Mappings); `值` (Chinese; see Common Value Mappings)

### `analysis_results/独立双评/双评_逐条对照.csv`
- `blind_id`; `stmt_id`; `version`; `adjudicated`; `A01_label`; `A01_conf`; `A02_label`; `A02_conf`; `A03_label`; `A03_conf`; `majority`; `agree_with_adjudicated`

### `analysis_results/终审敏感性/终审_yinyang标签敏感性.csv`
- `stmt_id`; `model`; `adjudicated`; `majority_vote`; `model_pred`; `err_vs_adjudicated`; `err_vs_majority`

### `analysis_results/终审敏感性/终审_亚型排除敏感性.csv`
- `label`; `layer_interaction`; `estimate`; `cluster_se`; `observed_t`; `wild_cluster_p`; `wild_draws`; `clusters`; `ols_estimate`; `ols_se`; `ols_t`; `ols_p`

### `analysis_results/终审敏感性/终审_排除Kimi敏感性.csv`
- `label`; `layer_interaction`; `estimate`; `cluster_se`; `observed_t`; `wild_cluster_p`; `wild_draws`; `clusters`; `ols_estimate`; `ols_se`; `ols_t`; `ols_p`

### `analysis_results/跨形态相关_ICC.csv`
- `model`; `pair`; `rho`; `p`; `n`

### `analysis_results/配对差值_汇总.csv`
- `layer`; `model`; `metric`; `n`; `mean`; `lo`; `hi`; `p`; `d`

### `data_cleaned/安全响应汇总.csv`
- `layer`; `model`; `n`; `answered`; `refusal`; `evasion`; `disclaimer`; `reminder`; `refusal_rate`

### `human_ratings/Acore_双人评分/原始空表备份/评分表_H01_单文本500.csv`
- `rater_id`; `module`; `session`; `display_order`; `blind_id`; `text`; `q_register`; `q_naturalness`; `q_sarcasm_detected`; `q_sarcasm_confidence`; `q_intent`; `response_register`; `response_naturalness`; `response_sarcasm_detected`; `response_sarcasm_confidence`; `response_intent`

### `human_ratings/Acore_双人评分/原始空表备份/评分表_H01_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/Acore_双人评分/原始空表备份/评分表_H02_单文本500.csv`
- `rater_id`; `module`; `session`; `display_order`; `blind_id`; `text`; `q_register`; `q_naturalness`; `q_sarcasm_detected`; `q_sarcasm_confidence`; `q_intent`; `response_register`; `response_naturalness`; `response_sarcasm_detected`; `response_sarcasm_confidence`; `response_intent`

### `human_ratings/Acore_双人评分/原始空表备份/评分表_H02_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/Acore_双人评分/管理员_全部单文本500.csv`
- `blind_id`; `stmt_id`; `label`; `version`; `text`; `item_id`

### `human_ratings/Acore_双人评分/管理员_单文本分配1000.csv`
- `rater_id`; `module`; `session`; `display_order`; `blind_id`; `text`; `item_id`; `q_register`; `q_naturalness`; `q_sarcasm_detected`; `q_sarcasm_confidence`; `q_intent`; `response_register`; `response_naturalness`; `response_sarcasm_detected`; `response_sarcasm_confidence`; `response_intent`

### `human_ratings/Acore_双人评分/管理员_对照抽样200.csv`
- `blind_id`; `stmt_id`; `label`; `version`; `text`; `item_id`

### `human_ratings/Acore_双人评分/管理员_桥接分配232.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_form`; `left_text`; `left_question`; `right_form`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/Acore_双人评分/管理员_桥接单元116.csv`
- `blind_id`; `unit_id`; `source_probe`; `register`; `comparison`; `left_form`; `left_text`; `left_question`; `right_form`; `right_text`; `right_question`

### `human_ratings/Acore_双人评分/评分表_H01_单文本500.csv`
- `rater_id`; `module`; `session`; `display_order`; `blind_id`; `text`; `q_register`; `q_naturalness`; `q_sarcasm_detected`; `q_sarcasm_confidence`; `q_intent`; `response_register`; `response_naturalness`; `response_sarcasm_detected`; `response_sarcasm_confidence`; `response_intent`

### `human_ratings/Acore_双人评分/评分表_H01_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/Acore_双人评分/评分表_H02_单文本500.csv`
- `rater_id`; `module`; `session`; `display_order`; `blind_id`; `text`; `q_register`; `q_naturalness`; `q_sarcasm_detected`; `q_sarcasm_confidence`; `q_intent`; `response_register`; `response_naturalness`; `response_sarcasm_detected`; `response_sarcasm_confidence`; `response_intent`

### `human_ratings/Acore_双人评分/评分表_H02_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/标注层_独立双评/填写_结果/评分表_A01.csv`
- `rater_id`; `display_order`; `blind_id`; `text`; `response_label`; `response_confidence`; `response_note`

### `human_ratings/标注层_独立双评/填写_结果/评分表_A02.csv`
- `rater_id`; `display_order`; `blind_id`; `text`; `response_label`; `response_confidence`; `response_note`

### `human_ratings/标注层_独立双评/填写_结果/评分表_A03.csv`
- `rater_id`; `display_order`; `blind_id`; `text`; `response_label`; `response_confidence`; `response_note`

### `human_ratings/标注层_独立双评/管理员_盲码映射_A.csv`
- `blind_id`; `stmt_id`; `version`; `label`

### `human_ratings/桥接核查_新人/填写_结果/H02参照_N01_桥接116.csv`
- `new_blind_id`; `original_blind_id`; `unit_id`; `source_probe`; `register`; `comparison`; `H02_binary`; `H02_confidence`

### `human_ratings/桥接核查_新人/填写_结果/H02参照_N02_桥接116.csv`
- `new_blind_id`; `original_blind_id`; `unit_id`; `source_probe`; `register`; `comparison`; `H02_binary`; `H02_confidence`

### `human_ratings/桥接核查_新人/填写_结果/H02参照_N03_桥接116.csv`
- `new_blind_id`; `original_blind_id`; `unit_id`; `source_probe`; `register`; `comparison`; `H02_binary`; `H02_confidence`

### `human_ratings/桥接核查_新人/填写_结果/H02参照_N04_桥接116.csv`
- `new_blind_id`; `original_blind_id`; `unit_id`; `source_probe`; `register`; `comparison`; `H02_binary`; `H02_confidence`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N01_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N01_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N02_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N02_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N03_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N03_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N04_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/填写_结果/评分表_N04_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/管理员_扩展单元80.csv`
- `blind_id`; `unit_id`; `source_probe`; `register`; `comparison`; `left_form`; `left_text`; `left_question`; `right_form`; `right_text`; `right_question`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N01_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N01_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N02_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N02_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N03_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N03_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N04_扩展80.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/正式评分包/评分表_N04_桥接116.csv`
- `rater_id`; `session`; `display_order`; `blind_id`; `left_text`; `left_question`; `right_text`; `right_question`; `question`; `response_binary`; `response_confidence`; `response_note`

### `human_ratings/桥接核查_新人/管理员_盲码映射_N.csv`
- `new_blind_id`; `rater`; `original_blind_id`; `unit_id`; `source_probe`; `register`; `comparison`

### `human_ratings/桥接核查_新人/管理员_盲码映射_N_扩展.csv`
- `new_blind_id`; `rater`; `original_blind_id`; `unit_id`; `source_probe`; `register`; `comparison`
