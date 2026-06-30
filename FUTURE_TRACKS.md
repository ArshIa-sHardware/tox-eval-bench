# Future Tracks: Paper 2 + ISEF Idea 2
*Saved 2026-06-08. Do not execute until Paper 1 is submitted (target: September 2026).*

---

## Paper 2: Full Zero-Shot Pipeline

**Target venues:** ICLR 2027 main track (January deadline) / Regeneron STS fall 2027 submission
**When to start:** October 2026, after Paper 1 NeurIPS workshop submission

### What Paper 2 adds on top of Paper 1

Paper 1 establishes the safety evaluation system (multi-agent debate + Tox-Eval Bench).
Paper 2 adds the generative front-end and a two-stage cascade architecture.

**New components for Paper 2:**

1. **Dirichlet Flow Matching sequence generator**
   - Repo: HannesStark/dirichlet-flow-matching
   - Purpose: generate novel CDR amino acid sequences (not just evaluate existing ones)
   - Input: target antigen structure → Output: novel CDR-H3 sequences to evaluate
   - This closes the loop: the system now proposes AND evaluates candidates

2. **ABodyBuilder4-STEROIDS cascade (Stage 2)**
   - Oxford OPIG April 2026 preprint
   - Trained on 4.2M MD simulation frames; generates 20–50 high-fidelity conformational snapshots
   - Role: high-fidelity validation for candidates that survive Stage 1 (our fast screen)
   - Wrapper: ~50 lines of Python around the OPIG API/model

3. **Two-Stage Cascade Architecture**
   ```
   Target antigen
        ↓
   Dirichlet FM → 10,000 CDR sequences
        ↓
   [STAGE 1 — fast screen]
   4D Flow Matching (our model) + Multi-Agent Debate
        ↓ survivors (~200-500 candidates)
   [STAGE 2 — high-fidelity validation]
   ABodyBuilder4-STEROIDS + Multi-Agent Debate (again)
        ↓ final verdict (~5-20 candidates)
   Forward for lab synthesis
   ```

4. **Agreement Rate Experiment**
   - What fraction of Stage 1 APPROVEs survive Stage 2?
   - If Stage 1 is predictive of Stage 2: high agreement → Stage 1 is clinically useful
   - If Stage 1 is uncorrelated with Stage 2: Stage 1 is unreliable → paper needs revision

5. **LLaVA-Med VLM Reporting** (deferred from Paper 1)
   - Generates structured pre-clinical report with 3D visualizations
   - Input: Stage 2 approved candidates → Output: interpretable report for wet-lab teams

### Paper 2 Central Claim
"A two-stage in silico pipeline that generates novel antibody CDR sequences and validates clinical safety at two fidelity levels reduces the pre-synthesis candidate pool by 99.9% while maintaining recall of FDA-approved antibodies above X%."

### Key Experiments for Paper 2
- Generate candidates for a known antigen (e.g., SARS-CoV-2 RBD)
- Compare agreement rate between Stage 1 and Stage 2
- Ablation: Stage 2 alone vs cascade (efficiency argument)
- Compare to REGN-COV2 historical development: how many of our Stage 2 approvals match their actual candidates?

---

## ISEF Idea 2: CDR-H3 Conformational Flexibility as Off-Target Toxicity Predictor

**Title:** "CDR-H3 Structural Flexibility Predicts Off-Target Toxicity in Therapeutic Antibody Candidates: A Conformational Ensemble Approach"

**Target:** ISEF 2027 (regional fair January–March 2027 → state → ISEF May 2027)

**Category:** Computational Biology and Bioinformatics (CBIO)

### The Biological Hypothesis
A flexible CDR-H3 loop samples more molecular shapes in solution → binds more incidental human protein targets → causes off-target toxicity in Phase I trials.

Prediction: antibodies that failed Phase I for toxicity reasons will have higher mean pairwise CDR-H3 RMSD across their conformational ensembles than FDA-approved antibodies.

### Method
1. Use the 4D flow matching model (from Paper 1) to generate conformational ensembles for all 100 Tox-Eval Bench antibodies
2. Isolate CDR-H3 residues from each ensemble (Chothia numbering: H95–H102)
3. Compute mean pairwise RMSD across the T=16 conformational snapshots for CDR-H3 specifically
4. Test whether RMSD separates toxicity failures from FDA-approved: AUC, Mann-Whitney U test, p-value
5. Cross-validate with CRP (Idea 1): does high RMSD + high CRP predict failure better than either alone?

### Decision Gate
- If 4D model achieves 2–5 Å CDR-H3 RMSD after full Colab training → pursue Idea 2 as primary
- If RMSD target not met by mid-August 2026 → fall back to Idea 1 only (CRP as toxicity predictor)

### ISEF Narrative
"I built a novel conformational ensemble generator for antibody structures from scratch, trained on 12,763 real X-ray crystallography structures. I then discovered that CDR-H3 loop flexibility — measured by structural diversity across the ensemble — predicts which antibodies will cause toxicity in Phase I clinical trials. This finding suggests a structural screen that could identify dangerous antibody candidates before they are ever synthesized."

### Why This Matches ISEF Winners
- One specific biological phenomenon: CDR-H3 flexibility → toxicity
- You built the instrument (4D model) AND made the discovery
- Clinical translation is one sentence: "prevents TGN1412-type disasters"
- Real data: 100 antibodies with known clinical outcomes
- Previously unsolvable: no tool existed to generate physical conformational ensembles for antibodies and link them to clinical outcomes

### Study Guide Needed
Generate ISEF study guide October 2026, after Paper 1 submission and before regional fair registration.

### Combined ISEF + Paper 1 Overlap
- Tox-Eval Bench (Paper 1) = the 100-antibody validation set (ISEF)
- 4D model (Paper 1) = the scientific instrument (ISEF)
- CRP (Paper 1 component) = cross-validates the flexibility hypothesis (ISEF)
- One body of experiments, two presentations, zero extra work

---

## Timeline Overview (All Tracks)

| Date | Paper 1 | Paper 2 | ISEF |
|---|---|---|---|
| Summer 2026 | Build + train + evaluate | — | Decision gate (RMSD target) |
| Sept 2026 | Submit NeurIPS workshop | — | — |
| Oct–Dec 2026 | Revisions / ML4H backup | Start Dirichlet FM + cascade | ISEF writeup |
| Jan 2027 | ICLR main submission | Paper 2 experiments | Regional fair |
| Mar 2027 | — | — | State fair |
| May 2027 | — | — | ISEF (if advancing) |
| Fall 2027 | — | Submit ICLR 2027 / STS | — |
