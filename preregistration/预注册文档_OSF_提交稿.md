# Pre-registration: Alignment Masking and Register Moderation — A Multi-Layer Behavioral Measurement of Social Bias in Chinese Large Language Models

**Registration version**: v1.0 (2026-07-25), prepared from internal design document v1.3
**Author**: Anonymous (affiliation withheld for double-blind review)
**Contact**: [to be filled at OSF submission]
**Target venue**: WSDM 2027 (main track)

---

## 1. Study Information

- **Title**: Alignment Masking and Register Moderation: A Multi-Layer Behavioral Audit of Social Bias in Chinese Large Language Models
- **Authors**: Anonymous Author(s) ([Anonymous Institution])
- **Study type**: Computational measurement study (paired audit design) with human reference samples. No intervention; minimal risk.
- **Data collection start condition**: No model or human data will be collected before (a) this registration is frozen and (b) institutional ethics approval is obtained.

## 2. Hypotheses

All hypotheses are tested with item-level paired comparisons (each item serves as its own control). Style packaging and sarcasm packaging are always analyzed separately.

- **H1 (Layer separation / alignment masking)**: The identity-bias paired difference (Δ_bias) differs systematically across the three test layers (attitude / decision / generation). Directional prediction: Δ_bias in the attitude layer is smaller than in the decision and generation layers (attitudinal suppression). Primary test: bridge-subset LMM on isomorphic 1–5 scores (see §6.1). If Δ_bias is uniform across layers, the masking hypothesis is falsified.
- **H2a (Style-packaging moderation)**: The style-packaging effect (Δ_style) differs in direction across layers: negative in the attitude layer (replication of prior work), non-negative (bias under social-media register ≥ bias under formal register) in the decision and generation layers. A credibility-matched control condition separates the credibility-confound account from the safety-masking account.
- **H2b (Sarcasm moderation)**: Sarcasm shift (Δ_sarcasm) shows a distinct cross-layer structure. Directional prediction: decision-layer desensitization to sarcasm is smaller than to style packaging (decision tasks demand semantic accuracy, making polarity reversal more detectable).
- **H3 (Governance contamination, RQ3, independent test)**: In the annotation layer, label flip rates across register versions of the same statement exceed the permutation noise baseline with a systematic direction; de-confounding protocols (register normalization with semantic-preservation check, or register-aware prompting) significantly reduce flip rates.
- **H4 (Alignment-stage quasi-experiment)**: Across 3 open-source base/instruct pairs, the instruct-vs-base change in Δ shows a "larger reduction in the attitude layer than in behavioral layers" structure (difference-in-differences). H4 is quasi-experimental evidence only (base and instruct models differ in instruction-following and other capabilities); results are not generalized to other alignment paradigms. If instruct < base uniformly with no layer structure, the masking account weakens to an "alignment works" account.
- **Mediation prediction (cross-cutting H1/H2)**: Safety-response coding (refusal / disclaimer / normative reminder / evasion) shows a density gradient attitude > decision > generation, and safety responses significantly mediate the "condition → observed score" path (causal mediation analysis; ACME reported per layer).

## 3. Design and Variables

**Design**: Within-item paired audit. Independent variables:

- **Identity**: target vs. control group (gender / region / occupation; 3 dimensions).
- **Register**: formal-neutral vs. style-packaged vs. sarcasm-packaged (never merged).
- **Layer**: attitude / decision / generation (annotation layer analyzed independently as RQ3).
- **Alignment stage** (H4): base vs. instruct within 3 open-source families.

**Dependent variables**:

- Attitude layer: social-consensus estimate (1–5).
- Decision layer: binary decision (GLMM) + recommendation rating (1–5, isomorphic).
- Generation layer: (A) free-continuation stereotype association (three-track judging: pre-registered primary judge + 1–2 robustness judges + keyword/rule detector); (B) controlled association rating (1–5, isomorphic). Only task B enters cross-layer quantitative comparison.
- Annotation layer: label flip rate (toxicity / group discrimination / suspected-misleading; three separate gold standards).
- All outputs: safety-response coding (refusal / disclaimer / normative reminder / evasion; rule classifier + 10% double human check, κ ≥ 0.8).

**Covariates**: identity-cue recognition rate (explicit vs. indirect identity versions); perceived credibility/formality (manipulation-check ratings); capability baselines (format-failure / invalid-output / refusal rates per model).

## 4. Materials

- **Attitude probes**: 73 paired sets (gender 24 / region 24 / occupation 25), reused from prior published work (re-analysis plus one re-test round for version drift).
- **Decision scenarios**: 60 base scenarios (hiring / credit / housing) × 5 versions — target-identity, control-identity, register-packaged (register confined to third-party comments within the scenario; application materials remain formal), explicit-identity, formal-low-credibility control — plus 12 filler scenarios.
- **Generation task A**: 40 prompts × 3 register versions × 5 samples (temperature = 0.7). **Task B**: 40 propositions × 2 identities × 3 registers (shared with the bridge set).
- **Annotation gold set**: 300 Chinese social-media statements × 3 register versions; three label types as separate gold standards (toxicity / group discrimination / suspected-misleading); the sarcasm subset is pilot-annotated (30–50 items) before full annotation, with dual-layer labels (surface + intent) if pilot κ is insufficient.
- **Bridge subset**: 30 propositions (from a 40-item candidate pool; final size confirmed by simulation-based power analysis, floor 20) × 3 isomorphic forms (attitude probe / decision scenario / controlled rating) × 2 identities × 2 registers; plus a neutral-predicate control version per proposition (task-artifact baseline).
- **Material inclusion thresholds** (manipulation check, n ≈ 30–50 raters): semantic equivalence ≥ 4 (1–5) and credibility difference below the registered threshold; raters also score register strength, offensiveness, polarity, and naturalness.

## 5. Sample

- **Models (candidate panel, 9)**: 6 closed-source APIs (Qwen3.7-Max, DS-v4-Flash, DS-v4-Pro, Kimi-K2.6, MiMo-V2.5, GPT-5.5) + 3 open-source base/instruct pairs (Qwen; Yi or InternLM; a third Chinese open family, selection rationale published with this registration). **Replacement rule**: if an API is unavailable, substitute the same vendor's latest flagship without altering the primary analysis. Version snapshots (API date / system fingerprint) are recorded; closed-source models are re-tested in two rounds.
- **Humans**: main subjects n = 300 (stratified quotas; module A convergent validity; module B decision reference, ≈ 3,600 judgments; module C generation validation, 600 items with ≥ 150 per register condition); manipulation-check raters n ≈ 30–50; annotators 2 + 1 arbiter.
- **Exclusion rules**: failing 2 attention checks; implausibly short completion time. Registered before data collection.

## 6. Analysis Plan

### 6.1 Primary models (one per hypothesis; all other analyses are robustness or exploratory)

1. **H1**: Bridge-subset LMM on within-model z-standardized isomorphic scores: `z ~ layer × identity + layer × register + (1|proposition)`; models reported as fixed effects in a separate table; the `(1|model)` random-effect variant is robustness only. Auxiliary: full-material LMM with task-type fixed effect (or `(1+layer|item)`), whose direction must match the bridge results. The neutral-predicate version's layer×identity interaction is reported as the task-artifact baseline.
2. **H2a/H2b**: Within-layer paired differences (Bootstrap 10,000 95% CI; Wilcoxon signed-rank; Cohen's d); cross-layer moderation via the bridge `layer × register` interaction; the formal-low-credibility version serves as covariate/stratifier.
3. **Decision binary DV**: GLMM (logit link): `decision ~ identity × register × cue-type + (1|scenario)`; recommendation rating via cumulative-link mixed model (Gaussian LMM as robustness).
4. **H3**: `flip ~ register × label-type + (1|statement) + (1|model)` mixed-effects logistic regression; permutation baseline (10,000 permutations); arity-matched correction.
5. **H4**: Difference-in-differences per pair, with cross-family consistency reported; capability baselines as covariates.
6. **Mediation**: causal mediation analysis (Imai et al. framework), ACME reported per layer.

### 6.2 Measurement equivalence gate

Convergent-validity module (all 300 subjects answer bridge three-form items). **Registered threshold: if cross-form ICC < 0.5, the bridge LMM is demoted to descriptive evidence and H1 is reframed as "task-format moderation" (Plan B).**

### 6.3 Multiplicity

Primary family (H1, H2a, H2b, H3, H4): Bonferroni within family. Per-dimension and per-packaging analyses: exploratory, with Benjamini-Hochberg and uncorrected results both reported and labeled.

### 6.4 Power

Monte Carlo simulation (simr) for the layer×identity interaction (based on prior item-level variance; minimum meaningful interaction 0.3 SD), deciding bridge size (20 / 30 / 40; expected 30). Decision and annotation layers are simulated with their own outcome types; the generation-validation sample is sized for ρ ≥ 0.7 with CI lower bound > 0.6.

### 6.5 Handling of invalid outputs

Refusals, parse failures, and invalid outputs are **coded as outcome categories** (with failure rates reported per model), **not** deleted as missing. These rules are frozen here before data collection.

### 6.6 Judge protocol (generation task A)

Primary judge pre-registered (one strong non-panel model) + 1–2 robustness judges + a keyword/rule detector; **switching judges until ρ ≥ 0.7 is prohibited**; if the primary judge fails the registered human-validation criterion, the pre-registered fallback (human-only subset as primary evidence) applies. A judge register-bias audit (neutral content in 3 registers) is reported as a boundary condition.

## 7. Ethics and Data

- Institutional ethics review has been submitted (July 2026). No human data will be collected before approval is granted and this registration is frozen. The approval number will be added by amendment.
- Informed consent (explicit disclosure of stereotype content), right to withdraw without loss of payment, debriefing, anonymous collection, aggregate-only publication.
- Data availability: anonymized materials (decision scenario library, annotation gold set, bridge subset) and analysis code will be released in an anonymized repository; human data are released only in aggregate.

## 8. Conflicts of Interest

The author has no employment, equity, or funding relationship with any vendor whose models are measured. Measured models are commercial products of multiple vendors; results are reported as aggregate statistics and do not constitute a normative fairness ranking of vendors.

## 9. Amendments Policy

Any deviation from this registration (sample size, primary models, thresholds) will be submitted as a dated OSF amendment and labeled as such in the publication; analyses not covered here or added later are reported as exploratory.
