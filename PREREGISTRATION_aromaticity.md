# Pre-Registration: CDR Aromaticity → Antibody Toxicity Class

**Date locked:** 2026-06-18
**Status:** Confirmatory hypothesis, registered BEFORE expanding the benchmark.

---

## Background (exploratory phase, already done)

On the current Tox-Eval Bench crystal subset (n=25: 18 FAERS-signal-confirmed,
7 clinically-tolerated), an exploratory scan of 8 CDR biophysical features found
that **CDR aromatic content** was the only feature separating the two toxicity
classes. The signal:

- Replicated across two independent metrics: sequence aromatic fraction
  (AUC 0.71) and SASA-weighted surface-exposed aromatic fraction (AUC 0.68).
- Cleared confound checks: not explained by FAERS report volume (r=-0.32, n.s.)
  or CDR length (r=-0.02).
- Was NOT statistically significant at current n (bootstrap 95% CI on AUC spans
  0.5; Bonferroni-corrected p > 1 across the 8 features tested).

This is hypothesis-generating, not confirmatory. The exploratory phase is closed.

## PRIMARY HYPOTHESIS (the only one this study confirms)

> Surface-exposed CDR aromatic fraction (`exp_aromatic_frac`, as defined in
> `scripts/cdr_structural_patches.py`) is **higher** in FAERS-signal-confirmed
> antibodies than in clinically-tolerated antibodies.

- **Single metric:** `exp_aromatic_frac` (SASA-weighted F/W/Y over IMGT CDR residues).
- **Test:** one-sided Mann-Whitney U (confirmed > tolerated).
- **Effect-size report:** ROC-AUC with bootstrap 95% CI.
- **Significance threshold:** α = 0.05, single test, no correction needed
  (only one pre-specified comparison).
- **Success criterion:** p < 0.05 AND bootstrap-AUC 95% CI lower bound > 0.5.

## Class definitions (locked)

- **FAERS-signal-confirmed:** ROR ≥ 2, χ² ≥ 4, n_reports ≥ 3 (existing rule).
- **Clinically-tolerated:** approved ≥ 5 years AND no FAERS signal AND
  no boxed warning *relevant to the immune / hepatic / off-target axis*
  (axis-relevance per the re-scraped `boxed_warning` field; off-axis BBWs such
  as cardiac/dermatologic/metabolic do NOT disqualify). cetuximab (infusion BBW
  = on-axis) is excluded from tolerated.

## Power target

To detect AUC ≈ 0.68 at 80% power, ~25–30 per class. Current confirmed n=18
(expandable), tolerated n=7. **Expansion goal: tolerated n ≥ 25 with crystal
structures.** Confirmed will be grown in parallel from existing FAERS hits that
have structures.

## Secondary / descriptive (NOT confirmatory, reported as exploratory only)

- Other TAP patch metrics (hydrophobic, positive, negative) — descriptive table.
- Per-mechanism breakdown (immune-related vs off-target vs hepatotox).
- Flexibility (ITsFlexible) — reported as the registered NULL result.

## Pre-committed interpretation of outcomes

- **If primary holds** (p<0.05, CI>0.5): aromaticity is a validated structural
  predictor of antibody toxicity class → paper headline.
- **If primary fails:** reported as a second null alongside flexibility. Paper
  stands on the benchmark + two characterized nulls + B-factor-inversion finding.

No outcome will be relabeled post hoc. The metric and test above are frozen.
