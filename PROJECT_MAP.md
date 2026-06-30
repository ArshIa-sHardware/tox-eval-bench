# Tox-Eval Bench — Project Map
# Read this before anything else. This is the spine of the project.

---

## What is this project? (One paragraph, no jargon)

Some antibody drugs cause serious side effects. Others are safe for years. Right now
there is no computational way to predict which category a new antibody drug will fall
into just from looking at its 3D structure. This project asks: does the chemical
character of the antibody's binding surface — specifically, how many aromatic
(ring-shaped, sticky) amino acids are exposed there — correlate with documented
toxicity signals in the FDA's adverse event database?

We collected 49 approved antibody drugs with published crystal structures, labeled
them toxic or tolerated using FDA data, measured one structural number per drug, and
tested whether that number separates the two groups. That is the entire project.

---

## The one number at the center of everything

    exp_aromatic_frac = (surface area of aromatic amino acids in CDR loops)
                        / (total surface area of CDR loops)

- "CDR loops" = the 6 small loops on every antibody that grab its target
- "aromatic amino acids" = F (phenylalanine), W (tryptophan), Y (tyrosine)
- "surface area" = SASA, computed by rolling a water molecule over the protein

Everything else in the project either (a) computes this number correctly, or
(b) tests whether the result is real.

---

## The five concepts you must understand before running any code

1. WHAT IS AN ANTIBODY — Y-shaped immune protein. Fv region = the two tips. VH + VL chains.
2. WHAT ARE CDRs — 6 loops at the very tip of the Y. H1 H2 H3 L1 L2 L3. Where binding happens.
3. WHAT IS SASA — Solvent Accessible Surface Area. How exposed a residue is. Computed by biotite.
4. WHAT IS FAERS — FDA adverse event database. ROR = how much more often a drug is reported for
   a side effect than expected. Our toxicity labels come from this.
5. WHAT IS AUC — Area Under the ROC Curve. If you pick one toxic and one tolerated drug at
   random, AUC = probability the toxic one has higher exp_aromatic_frac. 0.5 = chance. 1.0 = perfect.

---

## The data — what we have and where it comes from

| File | What it is | Where it came from |
|---|---|---|
| data/sabdab/pdb_files/*.pdb | 6945 crystal structure files | Downloaded from SAbDab (public DB) |
| data/tox_eval_bench/confirmatory_features_v2.csv | THE main results table | Computed by our pipeline |
| data/tox_eval_bench/tox_eval_bench_final.csv | Benchmark labels + FAERS data | Assembled in Phase 1 |
| data/tox_eval_bench/bench_sequences.csv | Amino acid sequences for each drug | Pulled from databases |
| data/tox_eval_bench/verified_chain_map.json | Which PDB chains are VH/VL for each drug | Verified manually + ANARCI |

---

## The pipeline — 6 steps, in order

```
STEP 1  Input: antibody name + PDB ID
        Output: which chains in the PDB are VH and VL
        Tool: ANARCI (reads amino acid sequence, assigns antibody numbering)
        Script: scripts/pdb_chain_utils.py  →  classify_chains()

STEP 2  Input: PDB file + VH/VL chain IDs
        Output: which residue position numbers are CDR residues
        Tool: ANARCI IMGT numbering (CDRs = positions 27-38, 56-65, 105-117)
        Script: scripts/pdb_chain_utils.py  →  get_cdr_residues()

STEP 3  Input: PDB file, keeping only VH + VL (antigen removed)
        Output: SASA value for every atom in the antibody
        Tool: biotite struc.sasa() — Shrake-Rupley algorithm
        Script: scripts/cdr_structural_patches.py  →  _residue_sasa()

STEP 4  Input: CDR residue IDs + per-residue SASA
        Output: exp_aromatic_frac (the one number)
        Script: scripts/cdr_structural_patches.py  →  _patch_metrics()

STEP 5  Input: exp_aromatic_frac for all 49 antibodies + labels (confirmed/tolerated)
        Output: AUC, p-value, bootstrap CI
        Script: WALKTHROUGH.ipynb Parts 4-5 / scripts/confirmatory_test.py

STEP 6  Input: all results
        Output: sensitivity analyses, negative controls, null results
        Scripts: seq_vs_struct_ablation.py, aggregation_propensity.py, bfactor_controls.py
```

---

## The results — what we found

PRIMARY (pre-registered, the main claim):
  exp_aromatic_frac is higher in confirmed-toxic antibodies than tolerated ones
  AUC = 0.708, p = 0.0083, 95% CI [0.549, 0.851]
  This means: pick one random toxic and one random tolerated drug — 70.8% chance
  the toxic one has higher CDR aromaticity.

NULL RESULTS (also real findings):
  - CDR flexibility (ITsFlexible model) does NOT separate toxic from tolerated. AUC ≈ 0.49.
  - SAP (hydrophobicity metric) is not significant after fixing chain detection. AUC=0.627, p=0.07.
  - Crystal B-factors are INVERTED in antibodies — CDRs have LOWER B-factors than framework
    in 78% of structures. B-factors are a broken proxy for CDR flexibility.

HONEST LIMITATIONS:
  - Class-controlled result (excluding IO drugs): p=0.042 but CI straddles 0.5, only n=12 confirmed
  - 6 structures have missing CDR residues (REMARK 465); sensitivity analysis weakens slightly
  - Structural SASA aromaticity is only marginally better than sequence counting (ΔAUC = 0.028)

---

## The models used (clarification)

ANARCI — NOT a model you trained. A published rule-based tool for antibody numbering.
biotite sasa() — NOT a model. A physics calculation (rolling sphere algorithm).
ITsFlexible — NOT trained by you. Pre-trained model from Oxford group. You ran inference only.
ABodyBuilder3 — NOT trained by you. Pre-trained structure prediction model. You ran inference
  on Colab to predict structures for antibodies without crystal structures. Those predicted
  structures are NOT in the final result (confirmatory_features_v2.csv). They were exploratory only.

There is NO neural network trained in this project. This is a structural bioinformatics study —
measurements from 3D structures compared between two groups using statistics.

---

## The 4 papers that are the direct foundation of this work

1. Chennamsetty et al. 2009, PNAS — introduced SAP, explains CDR surface chemistry and
   aggregation. Why surface hydrophobics matter for drug behavior.

2. Dunbar et al. 2014 — the SAbDab paper. The database our crystal structures come from.
   Read this to understand what SAbDab is and how it's maintained.

3. Spoendlin et al. 2025 (ITsFlexible) — the flexibility model we used to test the null.
   Read abstract + Figure 1 only.

4. Abanades et al. 2024 (ABodyBuilder3) — the structure prediction model from Colab.
   Read abstract only.

---

## What is NOT in this project (things that got mentioned but are not the core)

- Flow4D: mentioned in early planning, not implemented in final pipeline
- Z-scores: used in some early exploratory code, not in final result
- AlphaFold: mentioned early, not used in final pipeline
- Homology modeling: not relevant here, we use crystal structures
- Training any neural network: not done

---

## Known issues that must be disclosed in the paper

1. golimumab (5yoy): CDR-L3 residues 109-116 missing in crystal (all 6 Fab copies)
2. secukinumab (9sfx): CDR-L3 residues 106-115 missing in crystal
3. Both missing regions contain aromatic residues (W, F, Y) — so measured aromaticity
   is a conservative underestimate for these confirmed-toxic drugs
4. No alternative SAbDab structures exist for these two drugs

---

## Clean repository structure (target state before submission)

Independent_Research/
├── PROJECT_MAP.md          ← this file
├── WALKTHROUGH.ipynb       ← step-by-step runnable notebook
├── PREREGISTRATION_aromaticity.md  ← hypothesis locked before analysis
├── scripts/
│   ├── pdb_chain_utils.py         ← Step 1+2: chain detection and CDR mapping
│   ├── cdr_structural_patches.py  ← Step 3+4: SASA + aromaticity
│   ├── confirmatory_test.py       ← Step 5: statistics
│   ├── seq_vs_struct_ablation.py  ← Step 6a: sequence vs structure
│   ├── aggregation_propensity.py  ← Step 6b: SAP
│   └── bfactor_controls.py        ← Step 6c: B-factor controls
├── data/
│   ├── tox_eval_bench/
│   │   ├── confirmatory_features_v2.csv  ← FINAL RESULTS (source of truth)
│   │   ├── verified_chain_map.json       ← verified VH/VL assignments
│   │   ├── tox_eval_bench_final.csv      ← labels + FAERS data
│   │   └── bench_sequences.csv           ← amino acid sequences
│   └── sabdab/
│       └── pdb_files/  ← 6.3GB, not on GitHub, downloaded via script
└── README.md  ← how to reproduce everything from scratch
