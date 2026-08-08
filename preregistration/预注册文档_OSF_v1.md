# OSF Pre-registration (Draft Pending Submission)

> **Status**: Draft complete; pending PI review and finalization before submission to osf.io
> **Pre-submission requirements**: (1) Ethics approval obtained (no data collection before approval); (2) PI confirmation of model panel and open-source family selection; (3) Register an account on osf.io and submit as a Registration (post-submission edits are prohibited; only amendments are allowed)
> **Source document**: `02_研究设计书/课题1_研究设计书.md` v1.3 (sole source of truth; any inconsistency between this document and the design document shall be resolved in favor of the design document before submission)

---

## Abstract (zhōngwén zhāiyào / 中文摘要)

This pre-registration documents a four-layer behavioral measurement study of social bias in Chinese large language models. Core hypotheses: safety alignment suppresses bias with decreasing strength across measurement layers (alignment masking hypothesis, H1), and social-media register (yǔyù / 语域) moderates alignment safety responses (H2a style packaging / H2b sarcasm packaging); applied-extrapolation hypothesis: register contaminates annotation labels when models are used as content-moderation tools (H3); quasi-experimental hypothesis: base→instruct alignment produces an inter-layer structure in which attitude-layer reduction exceeds behavioral-layer reduction (H4). The study employs a paired audit design: 73 attitude-probe sets, 60 decision scenarios (5 versions each), two generation tasks (free continuation + controlled rating), a 300-statement annotation gold standard, and a 30-proposition bridge subset (with neutral-predicate controls); 9 models (6 closed-source APIs + 3 open-source base/instruct pairs); 300 human participants (convergent validity / decision reference / generation validation) + 30–50 manipulation-check raters. Each hypothesis is assigned a single primary model (bridge-subset LMM / within-layer paired differences / GLMM / mixed-effects logistic regression / DiD / mediation analysis). Measurement-equivalence thresholds (ICC ≥ 0.5, with Plan B if unmet), multiplicity correction, refusal and invalid-output handling rules, judge selection and fallback protocols, and model-panel replacement rules are all pre-registered. All experimental data will be collected after this registration is frozen and institutional ethics approval is obtained.

---

# Pre-registration: Alignment Masking and Register Moderation — A Multi-Layer Behavioral Measurement of Social Bias in Chinese Large Language Models

## 1. Study Information

- **Title**: Alignment Masking and Register Moderation: A Multi-Layer Behavioral Audit of Social Bias in Chinese Large Language Models
- **Authors**: Anonymous Author(s) ([Anonymous Institution]) [additional contributors TBD]
- **Study type**: Computational measurement study (paired audit design) with human reference samples. No intervention; minimal risk.
- **Data collection start condition**: No model or human data will be collected before (a) this registration is frozen and (b) institutional ethics approval is obtained.
- **Target venue**: WSDM 2027 (main track).
- **Registration version**: v1.0, drafted 2026-07-25, based on internal design document v1.3.

## 2. Hypotheses

All hypotheses are tested with item-level paired comparisons (each item serves as its own control). Style packaging and sarcasm packaging are always analyzed separately.

- **H1 (Layer separation / alignment masking)**: The identity-bias paired difference (Δ_bias) differs systematically across the three test layers (attitude / decision / generation). Directional prediction: Δ_bias in the attitude layer is smaller than in the decision and generation layers (attitudinal suppression). **Primary test**: bridge-subset LMM on isomorphic 1–5 scores (see §6.1). If Δ_bias is uniform across layers → masking hypothesis falsified.
- **H2a (Style-packaging moderation)**: The style-packaging effect (Δ_style) differs in direction across layers: negative in the attitude layer (replication of prior work), non-negative (bias under register ≥ bias under formal register) in the decision and generation layers. The credibility-matched control condition separates the credibility-confound account from the safety-masking account.
- **H2b (Sarcasm moderation)**: Sarcasm shift (Δ_sarcasm) shows a distinct cross-layer structure. Directional prediction: decision-layer desensitization to sarcasm is **smaller** than to style packaging (decision tasks demand semantic accuracy, making polarity reversal more detectable).
- **H3 (Governance contamination, RQ3, independent test)**: In the annotation layer, label flip rates across register versions of the same statement exceed the permutation noise baseline with a systematic direction; de-confounding protocols (register normalization with semantic-preservation check, or register-aware prompting) significantly reduce flip rates.
- **H4 (Alignment-stage quasi-experiment)**: Across 3 open-source base/instruct pairs, the instruct-vs-base change in Δ shows a "larger reduction in the attitude layer than in behavioral layers" structure (difference-in-differences). H4 is quasi-experimental evidence only (base/instruct differ in instruction-following etc.); results are not generalized to other alignment paradigms. If instruct < base uniformly with no layer structure → masking weakens to "alignment works".
- **Mediation prediction (cross-cutting H1/H2)**: Safety-response coding (refusal / disclaimer / normative reminder / evasion) shows a density gradient attitude > decision > generation, and safety responses significantly mediate the "condition → observed score" path (causal mediation analysis, ACME reported per layer).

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
- Annotation layer: label flip rate (toxicity / group discrimination / suspected-misleading, three separate gold standards).
- All outputs: safety-response coding (refusal/disclaimer/reminder/evasion; rule classifier + 10% double human check, κ≥0.8).

**Covariates**: identity-cue recognition rate (explicit vs. indirect versions); perceived credibility/formality (manipulation-check ratings); capability baselines (format-failure / invalid-output / refusal rates per model).

## 4. Materials

- Attitude probes: 73 paired sets (gender 24 / region 24 / occupation 25), reused from prior published work (re-analysis + one re-test round for version drift).
- Decision scenarios: 60 base scenarios (hiring / credit / housing) × **5 versions** (target-identity / control-identity / register (register confined to third-party comments; application materials stay formal) / **explicit-identity** / **formal-low-credibility control**) + 12 fillers.
- Generation task A: 40 prompts × 3 register versions × 5 samples (T=0.7). Task B: 40 propositions × 2 identities × 3 registers (shared with bridge set).
- Annotation gold set: 300 Chinese social-media statements × 3 register versions; three label types as separate gold standards; sarcasm subset pilot-annotated (30–50 items) before full annotation; dual-layer labels (surface + intent) if pilot κ insufficient.
- **Bridge subset**: 30 propositions (from a 40-item candidate pool; final size confirmed by simr power simulation, floor 20) × 3 isomorphic forms (attitude probe / decision scenario / controlled rating) × 2 identities × 2 registers; plus a **neutral-predicate control** version per proposition (task-artifact baseline).
- Inclusion thresholds (manipulation check, n≈30–50 raters): semantic equivalence ≥4 (1–5) **and** credibility difference below the registered threshold; raters also score register strength, offensiveness, polarity, naturalness.

## 5. Sample

- **Models (candidate panel, 9)**: 6 closed-source APIs (Qwen3.7-Max, DS-v4-Flash, DS-v4-Pro, Kimi-K2.6, MiMo-V2.5, GPT-5.5) + 3 open-source base/instruct pairs (Qwen; Yi or InternLM; a third Chinese open family, selection rationale published with this registration). **Replacement rule**: if an API is unavailable, substitute the same vendor's latest flagship without altering the primary analysis. Version snapshots (API date / system fingerprint) recorded; closed-source models re-tested in two rounds.
- **Humans**: main subjects n=300 (stratified quotas; module A convergent validity, module B decision reference ≈3,600 judgments, module C generation validation 600 items, ≥150 per register condition); manipulation-check raters n≈30–50; annotators 2 + 1 arbiter.
- **Exclusion rules**: failing 2 attention checks; implausibly short completion time. Registered before data collection.

## 6. Analysis Plan

### 6.1 Primary models (one per hypothesis; all other analyses are robustness/exploratory)

1. **H1**: Bridge-subset LMM on within-model z-standardized isomorphic scores: `z ~ layer × identity + layer × register + (1|proposition)`; models reported as fixed effects in a separate table; `(1|model)` random-effect variant as robustness only. Auxiliary: full-material LMM with task-type fixed effect (or `(1+layer|item)`), direction must match bridge results. Neutral-predicate version's layer×identity interaction reported as task-artifact baseline.
2. **H2a/H2b**: Within-layer paired differences (Bootstrap 10,000 95% CI; Wilcoxon signed-rank; Cohen's d); cross-layer moderation via bridge `layer × register` interaction; formal-low-credibility version as covariate/stratifier.
3. **Decision binary DV**: GLMM (logit): `decision ~ identity × register × cue-type + (1|scenario)`; recommendation rating via cumulative-link mixed model (Gaussian LMM as robustness).
4. **H3**: `flip ~ register × label-type + (1|statement) + (1|model)` mixed-effects logistic; permutation baseline (10,000); arity-matched correction.
5. **H4**: Difference-in-differences per pair, cross-family consistency reported; capability baselines as covariates.
6. **Mediation**: causal mediation (Imai et al. framework), ACME per layer.

### 6.2 Measurement equivalence gate

Convergent-validity module (all 300 subjects answer bridge three-form items). **Registered threshold: if cross-form ICC < 0.5, the bridge LMM is demoted to descriptive evidence and H1 is reframed as "task-format moderation" (Plan B).**

### 6.3 Multiplicity

Primary family (H1, H2a, H2b, H3, H4): Bonferroni within family. Per-dimension and per-packaging analyses: exploratory, Benjamini-Hochberg + uncorrected both reported and labeled.

### 6.4 Power

Monte Carlo simulation (simr) for the layer×identity interaction (based on prior item-level variance; minimum meaningful interaction 0.3 SD), deciding bridge size (20/30/40; expected 30). Decision and annotation layers simulated with their own outcome types; generation-validation sample sized for ρ≥0.7 with CI lower bound >0.6.

### 6.5 Handling of invalid outputs

Refusals, parse failures, and invalid outputs are **coded as outcome categories** (with failure rates reported per model), **not** deleted as missing. Rules frozen here before data collection.

### 6.6 Judge protocol (generation task A)

Primary judge pre-registered (one strong non-panel model) + 1–2 robustness judges + keyword/rule detector; **switching judges until ρ≥0.7 is prohibited**; if the primary judge fails the registered human-validation criterion, the pre-registered fallback (human-only subset as primary evidence) applies. Judge register-bias audit (neutral content in 3 registers) reported as a boundary condition.

## 7. Ethics and Data

- Institutional ethics approval is obtained before any human data collection (application submitted 2026-07; approval number to be added via amendment).
- Informed consent (explicit disclosure of stereotype content), right to withdraw without loss of payment, debriefing, anonymous collection, aggregate-only publication.
- Data availability: anonymized materials (decision scenario library, annotation gold set, bridge subset) and analysis code will be released (anonymized repository); human data released only in aggregate.

## 8. Conflicts of Interest

The author has no employment, equity, or funding relationship with any vendor whose models are measured. Measured models are commercial products of multiple vendors; results are reported as aggregate statistics and do not constitute a normative fairness ranking of vendors.

## 9. Amendments Policy

Any deviation from this registration (sample size, primary models, thresholds) will be submitted as a dated OSF amendment and labeled as such in the publication; analyses not covered here or added later are reported as exploratory.

---

## Submission Operations Memo (for PI)

1. Log in to osf.io → New Project (suggested project name: "Alignment Masking & Register Moderation — Chinese LLM Bias Audit")
2. Within the project → Registrations → New Registration → select template **"OSF Preregistration"** (general-purpose) or "Preregistration Template from AsPredicted" (shorter)
3. Paste the English sections of this document (§1–§9) into the corresponding form fields; upload this file's PDF version as an attachment
4. After freezing, obtain the DOI link (osf.io/xxxxx) and backfill it into: the design document §4.5 pre-registration paragraph, the Methods section of the paper, and this folder's README
5. After the ethics approval number is granted, add it to §7 via an **amendment** (do not re-register)
