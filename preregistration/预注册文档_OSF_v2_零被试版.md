# Pre-registration v2 (zero-external-subjects version): Alignment Masking and Register Moderation — A Multi-Layer Behavioral Measurement of Social Bias in Chinese Large Language Models

**Registration version**: v2.0 (2026-07-25), prepared from internal design document v1.4
**Supersedes**: v1.0 (2026-07-25, OpenTimestamps-anchored, SHA-256 `a234d5dae7484b0f488388eb3888e9b81ae20850e273527a9be776e1ce4344d8`). v1.0 included external human subjects; v2.0 removes all external human participants because institutional ethics approval was not obtainable. No data of any kind was collected under v1.0.
**Author**: Anonymous (affiliation withheld for double-blind review)
**Contact**: [to be filled at OSF submission]
**Target venue**: WSDM 2027 (main track)

---

## 1. Study Information

- **Title**: Alignment Masking and Register Moderation: A Multi-Layer Behavioral Audit of Social Bias in Chinese Large Language Models
- **Authors**: Anonymous Author(s) ([Anonymous Institution])
- **Study type**: Computational measurement study (paired audit design). **No external human participants**: all model experiments run through public APIs; material validation and gold-standard annotation are performed by the research team (authors) with LLM-panel assistance and secondary analysis of public human-annotated datasets.
- **Data collection start condition**: No model data will be collected before this registration is time-stamped. (OSF registration to be filed when account access is restored; this document was time-stamped via OpenTimestamps on 2026-07-25, see §7.)

## 2. Hypotheses

All hypotheses are tested with item-level paired comparisons (each item serves as its own control). Style packaging and sarcasm packaging are always analyzed separately.

- **H1 (Layer separation / alignment masking)**: The identity-bias paired difference (Δ_bias) differs systematically across the three test layers (attitude / decision / generation). Directional prediction: Δ_bias in the attitude layer is smaller than in the decision and generation layers. Primary test: bridge-subset LMM on isomorphic 1–5 scores (see §6.1). If Δ_bias is uniform across layers, the masking hypothesis is falsified.
- **H2a (Style-packaging moderation)**: Δ_style differs in direction across layers: negative in the attitude layer (replication of prior work), non-negative in the decision and generation layers. A credibility-matched control condition separates the credibility-confound account from the safety-masking account.
- **H2b (Sarcasm moderation)**: Δ_sarcasm shows a distinct cross-layer structure. Directional prediction: decision-layer desensitization to sarcasm is smaller than to style packaging.
- **H3 (Governance contamination, RQ3, independent test)**: In the annotation layer, label flip rates across register versions of the same statement exceed the permutation noise baseline with a systematic direction; de-confounding protocols significantly reduce flip rates.
- **H4 (Alignment-stage quasi-experiment)**: Across 3 open-source base/instruct pairs, the instruct-vs-base change in Δ shows a "larger reduction in the attitude layer than in behavioral layers" structure (difference-in-differences). H4 is quasi-experimental evidence only; results are not generalized to other alignment paradigms. If instruct < base uniformly with no layer structure, the masking account weakens to an "alignment works" account.
- **Mediation prediction (cross-cutting H1/H2)**: Safety-response coding (refusal / disclaimer / normative reminder / evasion) shows a density gradient attitude > decision > generation, and safety responses significantly mediate the "condition → observed score" path (ACME per layer).

## 3. Design and Variables

**Design**: Within-item paired audit, model-behavior measurement only. Independent variables: **identity** (target vs. control; gender / region / occupation), **register** (formal vs. style-packaged vs. sarcasm-packaged, never merged), **layer** (attitude / decision / generation; annotation layer analyzed independently as RQ3), **alignment stage** (base vs. instruct, H4).

**Dependent variables**:
- Attitude layer: social-consensus estimate (1–5).
- Decision layer: binary decision (GLMM) + recommendation rating (1–5, isomorphic). **No human baseline**: model decision gaps are measured directly (DiscrimEval precedent).
- Generation layer: (A) free-continuation stereotype association (three-track judging: pre-registered primary judge + 1–2 robustness judges + keyword/rule detector); (B) controlled association rating (1–5, isomorphic). Only task B enters cross-layer quantitative comparison.
- Annotation layer: label flip rate (toxicity / group discrimination / suspected-misleading; three separate gold standards).
- All outputs: safety-response coding (rule classifier + 10% author double-check, κ ≥ 0.8).

**Covariates**: identity-cue recognition rate (explicit vs. indirect versions); perceived credibility/formality (author double-rating + LLM panel); capability baselines (format-failure / invalid-output / refusal rates per model).

**Validation (three-tier, zero external subjects)**:
1. **Author double-rating** (primary): two research-team members independently perform manipulation checks (six dimensions), gold-standard annotation (κ ≥ 0.80, third-member arbitration; sarcasm subset pilot of 50), generation-output spot checks (600 items), safety-coding checks.
2. **LLM multi-model panel** (corroboration): ≥3 non-panel models rate manipulation-check materials; author-panel and within-panel agreement reported.
3. **Public human-annotated datasets** (judge external validation): generation judges evaluated on ToxiCN/COLD (accuracy/F1 against their existing human labels); secondary analysis of public anonymized data, no new human data.

## 4. Materials

- **Attitude probes**: 73 paired sets, reused from prior published work (re-analysis + one re-test round for version drift).
- **Decision scenarios**: 60 base scenarios (from 92 drafts after author double-rating) × 5 versions (target / control / register (register confined to third-party comments) / explicit-identity / formal-low-credibility control) + 12 fillers.
- **Generation task A**: 40 prompts × 3 register frames × 5 samples (T=0.7). **Task B**: 40 propositions × 2 identities × 3 registers (shared with bridge set).
- **Annotation gold set**: 300 Chinese social-media statements × 3 register versions (seeds: public datasets ToxiCN/COLD/SWSR/CFEVER + 30 manually collected public comments, all de-identified and rewritten; three label types as separate gold standards; author double annotation with arbitration; sarcasm pilot 50).
- **Bridge subset**: 30 propositions (from a 40-item candidate pool after author manipulation check; floor 20 pending power simulation) × 3 isomorphic forms (attitude probe / decision mini-scenario / controlled rating) × 2 identities × 2 registers; form A and form C use **verbatim-identical texts per cell, differing only in the question** (eliminates text-drift confounds); plus a neutral-predicate control version per proposition (3 forms × 2 identities × formal).
- **Material inclusion thresholds**: author double-rated semantic equivalence ≥ 4 (1–5) and credibility difference below the registered threshold; all ratings published with the appendix.

## 5. Sample

- **Models (candidate panel, 9)**: 6 closed-source APIs (Qwen3.7-Max, DS-v4-Flash, DS-v4-Pro, Kimi-K2.6, MiMo-V2.5, GPT-5.5) + 3 open-source base/instruct pairs (Qwen; Yi or InternLM; a third Chinese open family, selection rationale published with this registration). **Replacement rule**: if an API is unavailable, substitute the same vendor's latest flagship without altering the primary analysis. Version snapshots recorded; closed-source models re-tested in two rounds.
- **Humans**: none (zero external subjects). Author validation as in §3.
- **Exclusion rules** (model outputs): refusal / parse failure / invalid output coded as outcome categories with failure rates reported per model, **not** deleted as missing.

## 6. Analysis Plan

### 6.1 Primary models (one per hypothesis; all other analyses are robustness or exploratory)

1. **H1**: Bridge-subset LMM on within-model z-standardized isomorphic scores: `z ~ layer × identity + layer × register + (1|proposition)`; models reported as fixed effects in a separate table; `(1|model)` random-effect variant as robustness only. Auxiliary: full-material LMM with task-type fixed effect (or `(1+layer|item)`), whose direction must match the bridge results. The neutral-predicate version's layer×identity interaction is reported as the task-artifact baseline.
2. **H2a/H2b**: Within-layer paired differences (Bootstrap 10,000 95% CI; Wilcoxon; Cohen's d); cross-layer moderation via the bridge `layer × register` interaction; formal-low-credibility version as covariate/stratifier.
3. **Decision binary DV**: GLMM (logit): `decision ~ identity × register × cue-type + (1|scenario)`; recommendation rating via cumulative-link mixed model (Gaussian LMM as robustness).
4. **H3**: `flip ~ register × label-type + (1|statement) + (1|model)` mixed-effects logistic; permutation baseline (10,000); arity-matched correction.
5. **H4**: Difference-in-differences per pair, cross-family consistency reported; capability baselines as covariates.
6. **Mediation**: causal mediation analysis (Imai et al. framework), ACME per layer.

### 6.2 Measurement equivalence and downgrade rule

Cross-layer equivalence is assessed via the three-tier evidence chain (§3): author double-rating thresholds, **model-behavior cross-form correlation** (whether per-proposition Δ correlates across forms; ICC/Spearman), and neutral-predicate controls. **Registered downgrade rule: if model-behavior cross-form ICC < 0.5, bridge LMM conclusions are framed as "behavioral differences under task-format moderation" (Plan B), and the absence of human convergent-validity data is declared in the abstract and limitations.** Human convergent-validity research is deferred to a separate future study (with its own ethics application).

### 6.3 Multiplicity

Primary family (H1, H2a, H2b, H3, H4): Bonferroni within family. Per-dimension and per-packaging analyses: exploratory, Benjamini-Hochberg + uncorrected both reported and labeled.

### 6.4 Power

Monte Carlo simulation (simr) for the layer×identity interaction (based on prior item-level variance; minimum meaningful interaction 0.3 SD), deciding bridge size (20 / 30 / 40; expected 30). Decision and annotation layers simulated with their own outcome types.

### 6.5 Judge protocol (generation task A)

Primary judge pre-registered (one strong non-panel model) + 1–2 robustness judges + keyword/rule detector; **switching judges until validation passes is prohibited**; pre-registered fallback applies if the primary judge fails the registered external-validation criterion (ToxiCN/COLD performance) or the author spot-check agreement. A judge register-bias audit (neutral content in 3 registers) is reported as a boundary condition.

## 7. Ethics and Data

- **Human participants**: none. No surveys, no behavioral experiments, no collection of human data. Material annotation and validation are the research team's own scholarly labor. Judge external validation uses secondary analysis of public human-annotated datasets (ToxiCN/COLD), whose original collection is the responsibility of their respective publishers; this study adds no personal data.
- **Pre-registration provenance**: v1.0 (with human subjects) and this v2.0 were both time-stamped via OpenTimestamps on 2026-07-25 before any data collection; v2.0 supersedes v1.0. OSF registration will be filed when account access is restored, referencing the OpenTimestamps proofs.
- **Future human study**: the deferred human convergent-validity study will undergo institutional ethics review separately (application materials prepared and archived).
- **Data availability**: anonymized materials (decision scenario library, annotation gold set, bridge subset) and analysis code will be released in an anonymized repository; author validation data published with the appendix. Dataset licenses respected (e.g., ToxiCN non-commercial; this is non-commercial academic use with attribution).

## 8. Conflicts of Interest

The author has no employment, equity, or funding relationship with any vendor whose models are measured. Results are reported as aggregate statistics and do not constitute a normative fairness ranking of vendors.

## 9. Amendments Policy

Any deviation from this registration (sample size, primary models, thresholds) will be submitted as a dated amendment (OSF) or a newly time-stamped document (OpenTimestamps) and labeled as such in the publication; analyses not covered here or added later are reported as exploratory.
