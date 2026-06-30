# Virtual Pre-Clinical Trials
### A Multi-Agent Framework for In Silico Clinical Safety Evaluation of Antibody Conformational Ensembles

**Researcher:** Arshia Sharda (independent high-school researcher) · Collaborators: Excel Widjaja, Celina Li
**Status:** Active · seeking faculty research mentorship/advising · Target venue: NeurIPS 2026 workshop

---

## One-line summary
We are building the first system that converts an antibody's **conformational ensemble** (how the molecule flexes) into a **clinical safety / developability prediction**, arbitrated by a multi-agent reasoning system and benchmarked against real clinical-trial outcomes.

## Problem
Roughly 90% of antibody drug candidates fail in development, and a recurring, measurable driver is **polyspecificity** — nonspecific "sticky" binding to unrelated human proteins (Jain et al., *PNAS* 2017). Today's generative antibody AI (e.g., Chai-2, DiffAb) optimizes "does it bind the target?" and ignores safety. The one standard structure-based safety screen, **TAP** (Raybould et al., *PNAS* 2019), judges from a **single static structure with fixed rules** — it cannot reason over conformational flexibility, which immunology links directly to polyreactivity. Notably, the field has explicitly stated that **no in silico method exists to predict an antibody's off-target cross-reactivity early in development** (Marchand et al., *IJMS* 2022).

## Approach (three contributions)
1. **Conformational ensemble flow matching for antibodies.** An SE(3)-equivariant model (equivariant message passing with an equivariant velocity readout + cross-conformation attention) that generates an ensemble of 16 backbone conformations from sequence, trained on 12,763 SAbDab structures. We frame this as a *coupled-ensemble* generator — a set of conformations linked by cross-conformation attention — not a model of temporal dynamics; the novelty is applying the ensemble to clinical safety, not a new dynamics formulation.
2. **Multi-agent safety arbitration.** A debate among a Physicist agent (binding ΔG / stability), a Toxicologist agent (tissue-resolved cross-reactivity using GTEx / Human Protein Atlas transcriptomics), and a Lead Scientist arbitrator — the first port of clinical multi-agent reasoning (cf. AgentClinic) to molecular antibody safety.
3. **Tox-Eval Bench.** A benchmark linking antibody structure/ensemble to **clinical-stage outcomes**, with labels sourced from established databases (Thera-SAbDab, YAbS, Jain 2017).

## What is genuinely novel (stated honestly)
We do **not** claim a more accurate sequence-based polyreactivity classifier — that field is mature. Our contribution is **interpretable, tissue-resolved, ensemble-aware** safety reasoning: instead of a single polyreactivity score, the system flags *which tissues* may be at risk and *why* (which flexible loop), and is benchmarked on real outcomes. We adapt the tissue-resolved transcriptomic paradigm (proven for T-cell receptors in ARDitox/CrossDome) to antibodies for the first time, integrated with conformational flexibility.

## Methodology highlights & scientific rigor
- **Endpoint:** polyspecificity / developability risk (a measured quantity), not vague "toxicity."
- **Primary baseline:** TAP (single-structure, fixed-rule) — we test whether ensemble + reasoning beats it.
- **Flexibility grounding:** we validate generated per-residue flexibility against crystallographic B-factors (kept independent of training), directly addressing the limitation that the model trains on static crystal structures.
- **Ablations:** no-Toxicologist; single-agent (no debate); static single-structure vs ensemble; full system. Statistics via McNemar's test + bootstrap CIs.

## Current status
The full training and evaluation pipeline is implemented and validated end-to-end (reproducible seeding, leakage-free PDB-grouped train/val split, EMA, mixed precision, checkpoint-resume). Full-scale training and Tox-Eval Bench construction are underway.

## What I am seeking
Scientific mentorship/advising on: (a) validating conformational-ensemble realism, (b) rigorous benchmark design for clinical-outcome prediction, and (c) framing the multi-agent contribution for a top-tier ML venue. I am self-directed and do the implementation; I am looking for guidance, critique, and (ideally) a co-advising relationship toward a workshop submission.

## Selected references
- Jain et al., *Biophysical properties of the clinical-stage antibody landscape*, PNAS 2017.
- Raybould et al., *Five computational developability guidelines (TAP)*, PNAS 2019.
- Raybould et al., *Thera-SAbDab*, Nucleic Acids Research 2020.
- Jing et al., *AlphaFold meets Flow Matching for protein ensembles (AlphaFlow)*, ICML 2024.
- Bose et al., *SE(3) Stochastic Flow Matching (FoldFlow)*, 2023.
- Marchand et al., *In silico antibody similarity predicts off-target reactivity*, IJMS 2022.
- Schmidt et al., *AgentClinic*, 2024.
