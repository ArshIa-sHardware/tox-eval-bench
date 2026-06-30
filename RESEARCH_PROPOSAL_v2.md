# Virtual Pre-Clinical Trials: A Multi-Agent Framework for In Silico Clinical Safety Evaluation of Antibody Conformational Ensembles

**Proposal v2 — updated June 2026.** Rebuilt on the original mentor template.
Contributors: mentor (Josh Chatterjee), Excel Widjaja, Arshia Sharda, Celina Li.

---

## ⚠️ READ FIRST — What changed from v1, and why

| # | Change | Why |
|---|---|---|
| 1 | **Scope split into Phase 1 (Sept paper) vs Phase 2 (deferred).** Phase 1 = *safety evaluation* of existing antibodies. De novo design, forced mutation, and VLM reporting move to Phase 2. | v1 fused two papers. Trying to build de novo design + safety + benchmark by September is not achievable and dilutes the contribution. |
| 2 | **Primary endpoint changed from "toxicity" → "polyspecificity / developability risk."** | "Toxicity / clinical failure" is multi-causal and noisy. Polyspecificity (PSR) is *directly measured*, *structure-linked*, and literature-supported as a failure driver. |
| 3 | **TAP (Therapeutic Antibody Profiler) added as the mandatory primary baseline.** | TAP is the existing structure-based safety screen. A reviewer's first question is "why not just TAP?" We answer by beating it. |
| 4 | **Benchmark labels now sourced from Thera-SAbDab + YAbS + Jain 2017**, not hand-curation. | Established, citable clinical-stage labels = far more credible than a self-picked 100. |
| 5 | **B-factor flexibility grounding added.** | Our 4D model trains on *static* crystals. B-factors validate that the generated flexibility is real, not hallucinated. Defeats the main reviewer attack. |
| 6 | **Baselines corrected.** Chai-2 / FlowAb are *design* models → moved to Phase 2. Phase 1 baselines = TAP, single-agent LLM, static-3D. | Chai-2/FlowAb solve a different task (design), not safety evaluation. |
| 7 | **Placeholder citations flagged** (FlowAb, ABBI Bench, AbRank, Flab links). | Several v1 links were marked "representative" — they must be verified before submission. |

**Decisions still open for the team (flagged ☐ throughout).**

---

## 1. Relevant Past Papers — *How is it done today, and what are the limits?*

Organized by the *task* each paper solves, because v1 mixed three different tasks.

### A. De novo antibody DESIGN (generate a new binder) — *context, not our task*

**Chai-2** — Boitreaud et al., bioRxiv July 2025. [doi:10.1101/2025.07.05.663018](https://doi.org/10.1101/2025.07.05.663018)
- *Summary:* Zero-shot de novo antibody design reaching a reported ~16% wet-lab hit rate without templates.
- *Gap:* Static 3D snapshots; evaluates **binding only** — no flexibility, no safety/developability screen.

**DiffAb** — Luo et al., NeurIPS 2022. [tamarind.bio/diffab](https://www.tamarind.bio/tools/diffab)
- *Summary:* Antigen-conditioned diffusion co-designing CDR sequence + structure.
- *Gap:* Single static structure; binding-focused; no safety reasoning.

**AbMEGD** — IJCAI 2025. [arXiv:2506.20957](https://arxiv.org/abs/2506.20957)
- *Summary:* Multi-scale E(3)-equivariant diffusion; beats DiffAb on CDR-H3 amino-acid recovery and RMSD.
- *Gap:* Still de novo design for *binding*; no ensemble, no clinical safety.

**AbEgDiffuser** — JCTC 2025. [pubs.acs.org](https://pubs.acs.org/doi/10.1021/acs.jctc.5c00990)
- *Summary:* Equivariant-GNN diffusion co-design with evolutionary constraints.
- *Gap:* Design task; no conformational ensemble or safety filter.

> **Takeaway:** These are design models. Our Phase 1 paper does **not** compete with them — we evaluate, not design.

### B. Conformational ENSEMBLE generation (model how a given antibody wiggles) — *our true neighbors*

**ABodyBuilder4-STEROIDS** — bioRxiv 2026. [link](https://www.biorxiv.org/content/10.64898/2026.04.14.718378v1.full)
- *Summary:* SOTA antibody ensemble generator trained on **4.2M MD frames**.
- *Gap:* Generates ensembles but **stops there** — never connects flexibility to clinical safety. **← the gap we fill.** (Used as our ensemble-quality baseline.)

**AlphaFlow / AlphaFlow-MD** — Jing et al., ICML 2024. [github](https://github.com/bjing2016/alphaflow)
- *Summary:* AlphaFold + flow matching to sample protein conformational ensembles.
- *Gap:* General proteins; independent-sample conformations; no safety application.

**FlowAb** — Chen et al., 2026. ☐ **[VERIFY — v1 link `arXiv:2512.15234` was marked "representative"; confirm real citation before use]**
- *Summary (as described):* Latent flow matching for fast 4D antibody–antigen co-folding.
- *Gap:* No biological/safety filter — generates shapes without checking cross-reactivity.

### C. Developability & safety SCREENING — *what we improve on*

**TAP (Therapeutic Antibody Profiler)** — Raybould et al., PNAS 2019. [doi:10.1073/pnas.1810576116](https://www.pnas.org/doi/10.1073/pnas.1810576116)
- *Summary:* The standard computational developability screen — five geometric/charge guidelines (CDR length, hydrophobic patches, +/- charge patches, charge symmetry) from **one** homology model.
- *Gap:* **Single static structure, fixed thresholds, no reasoning.** ← our primary baseline; we use the *ensemble* + multi-agent reasoning.

**Jain et al. 2017** — PNAS. [doi:10.1073/pnas.1616408114](https://www.pnas.org/doi/10.1073/pnas.1616408114) (+ nonspecificity follow-up, [PNAS 2023](https://www.pnas.org/doi/10.1073/pnas.2306700120))
- *Summary:* 12 biophysical assays (incl. polyspecificity/PSR) on **137 clinical-stage antibodies**; red-flag count drops with clinical advancement.
- *Gap:* Wet-lab assays, not a predictive in-silico model. ← we provide the labels + predict them.

**Polyreactivity ↔ flexibility** — [mAbs 2022, PMC8726659](https://pmc.ncbi.nlm.nih.gov/articles/PMC8726659/); [Front. Immunol. 2018, PMC6330313](https://pmc.ncbi.nlm.nih.gov/articles/PMC6330313/)
- *Summary:* Polyreactive antibodies have **more flexible paratopes**; CDR-H3 ensemble diversity tracks binding promiscuity; polyreactivity is a documented clinical-failure risk.
- *Gap:* Establishes the biology but provides no generative tool to *measure* flexibility at scale. ← our 4D model supplies this.

### D. Multi-agent clinical reasoning — *our method inspiration*

**AgentClinic** — Schmidt et al., arXiv May 2024. [arXiv:2405.07960](https://arxiv.org/abs/2405.07960)
- *Summary:* Multi-agent LLMs outperform single models in simulated clinical decisions.
- *Gap:* Patient dialogue/diagnosis only — never applied to molecular-level drug safety. ← we port the debate paradigm to antibody screening.

### E. Foundational generative method

**FoldFlow** — Bose et al., 2023. [arXiv:2306.15622](https://arxiv.org/abs/2306.15622)
- *Summary:* SE(3) flow matching for protein backbone generation.
- *Gap:* Single-structure generation; our contribution applies **coupled-ensemble generation** (a set of conformations with cross-conformation attention, not a trajectory) to clinical safety.

---

## 2. Motivation

**The problem.** ~90% of drug candidates fail in development, with off-target/safety and developability liabilities a major driver (Wong, Siah & Lo, *Biostatistics* 2019, [doi:10.1093/biostatistics/kxx069](https://doi.org/10.1093/biostatistics/kxx069)). For antibodies specifically, **polyspecificity** — sticky, nonspecific binding to unrelated human proteins — is a measured, recurring cause of failure (Jain 2017).

**Why current practice is insufficient.** Generative antibody AI (Chai-2, DiffAb, FlowAb) optimizes "does it bind?" and ignores safety. The one standard safety tool, TAP, judges from a **single static structure** with **fixed rules** — it cannot reason about *conformational flexibility*, which the immunology literature directly links to polyreactivity.

**Why our idea solves it.** We build a *Virtual Pre-Clinical Trial* for **evaluation**: generate a candidate's **conformational ensemble** (4D flow matching), then pass it to a **multi-agent debate** — a Physicist (binding/stability) and a Toxicologist (GTEx/HPA cross-reactivity) arbitrated by a Lead Scientist — that predicts polyspecificity/developability risk.

**Why it should work.** Flexibility → polyreactivity is biologically established; we make it *measurable* and *reasoned-over*. Splitting roles into a debate (vs one LLM) reduces premature approvals, and grounding the Toxicologist in real human transcriptomics gives a non-arbitrary safety signal.

---

## 3. Key Ideas / Contributions / Novelty

**Research question (Phase 1):**
> *Does evaluating an antibody's **conformational ensemble** through a **multi-agent debate** grounded in human transcriptomic data predict polyspecificity/developability risk better than single-structure, fixed-rule tools (TAP) and single-agent baselines?*

**Three contributions:**
1. **Conformational ensemble flow matching for antibodies** — an SE(3)-equivariant generator of a coupled set of conformations (cross-conformation attention; an ensemble model, not a temporal/dynamics model), validated against crystallographic B-factors. ("4D" elsewhere = 3D structure × conformation-ensemble axis, not physical time.)
2. **Multi-agent safety arbitration** — first port of clinical multi-agent debate (AgentClinic-style) to molecular antibody safety: Physicist (ΔG) + Toxicologist (GTEx cross-reactivity) + Lead Scientist.
3. **Tox-Eval Bench** — first benchmark linking antibody structure/ensemble to **real clinical-stage outcomes**, labels sourced from Thera-SAbDab / YAbS / Jain 2017.

**The paradigm shift:** from *structure prediction* → *in silico clinical-viability evaluation*.

☐ **Note (resolved):** the model is framed as a coupled conformational **ensemble** (cross-conformation attention), NOT a temporal trajectory. The earlier "temporal correlation" novelty claim was dropped as unsupported — training targets are exchangeable perturbations, so there is no genuine dynamics. Novelty rests on the safety application + ensemble-aware reasoning, not on dynamics.

---

## 4. Methods (Phase 1 — evaluation pipeline)

**Input:** an existing antibody sequence (from the benchmark). *(Phase 2 replaces this with de novo generation.)*

```
[Antibody sequence]
        ↓
[Step 1: 4D Flow Matching] → T=16 conformational ensemble
        ↓
[Step 2: Feature extraction] → per-CDR RMSF, ensemble spread,
                                 ESM-2 sequence features
        ↓
[Step 3: Multi-Agent Debate]
   • Physicist     → binding ΔG (Rosetta) + stability across ensemble
   • Toxicologist  → cross-reactivity vs GTEx/HPA (ESM-2 RAG)
   • Lead Scientist→ arbitrates: APPROVE iff ΔG < −8.0 AND CRP < 0.3
        ↓
[Step 4: Prediction] → polyspecificity / developability risk
        ↓
[Evaluation vs TAP, on Tox-Eval Bench]
```

**Deferred to Phase 2 (mark clearly):** Lead Scientist *forcing toxicity-reducing mutations* (requires the design front-end); the **generative VLM report** with 3D bounding boxes (LLaVA-Med, [arXiv:2306.00890](https://arxiv.org/abs/2306.00890)).

---

## 5. Experimental Setup

**The task:** present each antibody's 4D ensemble to the system; Physicist asks "does it bind?", Toxicologist asks "does it cross-react with human tissue?"; Lead Scientist returns Approve / Reject. Score against known clinical labels.

**Baselines (Phase 1):**
- **Control 1 — TAP** (single static structure, fixed rules). *Primary baseline.*
- **Control 2 — Single-agent LLM** ("evaluate binding and safety" in one prompt).
- **Control 3 — Static-3D** (swap 4D ensemble for one structure; isolates the value of flexibility).
- *(Phase 2 adds Chai-2 / FlowAb as generation baselines.)*

**Ablations:**
- **A — No Toxicologist** (Physicist only): isolates the transcriptomic filter.
- **B — Single agent / no debate**: tests whether *debate* (not just the agents) reduces premature approvals. **Load-bearing for novelty.**
- **C — Static 3D vs 4D**: proves conformational flexibility adds value.
- **D — Full system.**

**Statistics:** McNemar's test (vs TAP) + bootstrap CIs on F1/FDR.

---

## 6. Datasets and Evaluation

| Dataset | Role | Phase | Citation |
|---|---|---|---|
| **SAbDab** | Train 4D model (structures) | 1 | Dunbar et al., NAR 2014 |
| **PDB B-factors** | Flexibility ground truth (already in SAbDab PDBs) | 1 | — |
| **Thera-SAbDab** | Clinical-stage labels for benchmark | 1 | Raybould et al., NAR 2020 |
| **YAbS** | Clinical-stage labels (2,900+ candidates) | 1 | Antibody Society, 2025 |
| **Jain 2017** | Measured polyspecificity (PSR) labels | 1 | Jain et al., PNAS 2017 |
| **GTEx** | Healthy-tissue baseline (Toxicologist RAG) | 1 | Lonsdale et al., Nat. Genet. 2013 |
| **Human Protein Atlas** | Tissue cross-reactivity reference | 1 | — |
| **OAS** | Sequence diversity for de novo generation | 2 | Olsen et al., Protein Sci. 2022 |
| **ABBI Bench** | Binding benchmark | 2 ☐ verify link | — |

**Tox-Eval Bench:** ~100 clinical-stage antibodies (failures vs approved/safe), labels from Thera-SAbDab/YAbS/Jain. ☐ **Decision: final size + inclusion criteria.**

**Evaluation metrics:**
- *Structural:* RMSD; **per-CDR RMSF**; **B-factor↔RMSF Pearson r** (flexibility validation).
- *Safety:* Cross-Reactivity Probability (0–1); **polyspecificity prediction AUC** (vs Jain PSR).
- *Agentic:* Precision / Recall / F1 / **FDR** of Lead Scientist decisions on Tox-Eval Bench; McNemar vs TAP.

☐ **Replace v1's "AbRank" and "Flab" placeholder tools** with verified citations or drop. *(AbRank, ABBI Bench, Flab links in v1 were marked "representative.")*

---

## 7. Ideal Results / Hypothesis

**Hypothesis:** the ensemble + multi-agent debate predicts polyspecificity/developability risk with **≥40% lower false-approval rate** than TAP, single-agent, and static-3D baselines, **at equal or better recall** of safe (approved) antibodies.

**Proof:** on Tox-Eval Bench, our pipeline shows significantly higher F1 / lower FDR than TAP (McNemar p < 0.05), and per-CDR ensemble flexibility correlates with measured polyspecificity (Jain PSR). Bonus: model RMSF correlates with crystal B-factors (flexibility is real).

---

## 8. Potential Limitations (stated honestly)

- **Static training data.** The 4D model trains on single crystal snapshots; generated flexibility is *learned diversity*, not MD-grade dynamics. **Mitigation:** B-factor validation + reframe claim to "developability/polyspecificity risk"; small MD validation set as Phase-2 stretch.
- **In silico ≠ in vivo.** Transcriptomic cross-reactivity is a proxy; rare interactions may be missed.
- **LLM hallucination** (Ji et al., ACM Comput. Surv. 2023, [arXiv:2211.04089](https://arxiv.org/abs/2211.04089)): calibrate agents to a conservative threshold (reject-leaning).
- **Dataset bias:** SAbDab over-represents certain germlines; Tox-Eval Bench is small (~100). Report as a limitation; consider sequence-identity-clustered splits before journal submission.

---

## Phase 2 (deferred — North Star, post-September)

De novo design (Dirichlet FM) → 4D ensemble → multi-agent debate **with forced mutation** → ABB4-STEROIDS high-fidelity validation cascade → **generative VLM pre-clinical report** (LLaVA-Med). See `FUTURE_TRACKS.md`.
