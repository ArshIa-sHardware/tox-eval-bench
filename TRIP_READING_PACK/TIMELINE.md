# Project Timeline — Realistic for a Month Away
# Today: June 29, 2026
# Target: Paper draft ready by August 20, 2026

---

## WEEK 1 — UNDERSTAND (no code, no decisions yet)
### Goal: Be able to explain the project to a stranger by end of week.

Day 1-2: The biology
  [ ] Read 01_WHAT_IS_THE_PROJECT.md fully
  [ ] Watch the antibody structure video (06_VIDEOS_AND_RESOURCES.md Block 1)
  [ ] Watch the protein structure video (Block 2)
  [ ] Answer questions 1-7 in 07_QUESTIONS_TO_ANSWER.md in your own words in a Google Doc

Day 3: The data and labels
  [ ] Read 05_PAPERS_TO_READ.md — Paper 1 (Chennamsetty) and Paper 2 (SAbDab)
      Read ONLY what it says to read — abstract + intro + one figure each
  [ ] Go to rcsb.org, search "adalimumab", open 6CR1, click 3D View
      You are looking at the actual data file your project uses
  [ ] Go to FDA FAERS dashboard, search adalimumab, look at adverse events listed
      You are looking at where the toxicity labels come from
  [ ] Answer questions 8-12 in 07_QUESTIONS_TO_ANSWER.md

Day 4: The pipeline and statistics
  [ ] Watch the AUC-ROC video (Block 4 in 06_VIDEOS_AND_RESOURCES.md)
  [ ] Watch the Mann-Whitney video (Block 4)
  [ ] Read PROJECT_MAP.md — the pipeline section (6 steps)
  [ ] Answer questions 13-19 in 07_QUESTIONS_TO_ANSWER.md

Day 5: The models and tools
  [ ] Read 05_PAPERS_TO_READ.md — Paper 3 (ITsFlexible) and Paper 4 (ABodyBuilder3)
      Abstract only for each
  [ ] Answer questions 20-25 in 07_QUESTIONS_TO_ANSWER.md

Day 6-7: Synthesis
  [ ] Read PROJECT_MAP.md — results section and known issues section
  [ ] Write your own 1-paragraph summary of the project WITHOUT looking at any file
  [ ] Do the 3-minute out-loud explanation (end of 07_QUESTIONS_TO_ANSWER.md)
  [ ] Write down: what do YOU think the two biggest weaknesses of this project are?
      Not what I told you. What do you actually think after reading everything?

---

## WEEK 2 — DECIDE (still no code, but now you make your own calls)
### Goal: Know exactly what Round 2 looks like before touching any code.

Day 1-2: Literature search — find what already exists
  Search Google Scholar for these phrases one at a time:
    "antibody CDR aromaticity toxicity"
    "antibody polyreactivity CDR surface"
    "therapeutic antibody developability structure"
    "antibody drug safety computational prediction"

  For each relevant paper you find:
  [ ] Read abstract only
  [ ] Answer: does this paper make our project more or less novel?
  [ ] Write one sentence on how our project relates to it
  Goal: identify 5-8 papers in the surrounding area. This becomes Related Work.

Day 3: Make your own decisions about scope
  Write answers in a Google Doc. These are YOUR conclusions:

  Decision 1: Crystal structures only, or include predicted structures (ABodyBuilder3)?
    Crystal = measured atom positions, more accurate SASA
    Predicted = computed from sequence, less accurate but more antibodies available
    What do you think? Why?

  Decision 2: Include the flexibility analysis (ITsFlexible) in the paper?
    It was a null result — showed flexibility does NOT predict toxicity
    Is a null result worth including? What does it add?
    Your call.

  Decision 3: Include Flow4D?
    Flow4D is a model YOU trained on Colab that generates CDR loop shapes
    It was originally planned as a way to study conformational ensembles
    Does it fit the paper as-is, or is it a separate future project?
    Your call.

  Decision 4: What is the paper title?
    Write 3 candidates. Pick the one most honestly describing what you found.

  Decision 5: What is the one-sentence contribution?
    "We show that _______ , using _______ , enabling _______."

Day 4-5: Draft the paper structure (bullet points only, no full sentences yet)

  ABSTRACT — 5 sentences:
    1. The problem
    2. What we did
    3. Main finding with number
    4. Supporting findings / null results
    5. What this means for the field

  INTRODUCTION — 3 paragraphs:
    Para 1: why antibody drug toxicity matters clinically
    Para 2: what computational approaches exist and what gap remains
    Para 3: what this paper specifically contributes

  METHODS — list of sections:
    - Benchmark construction (FAERS labels, criteria, SAbDab structures)
    - Chain detection and CDR identification (ANARCI, IMGT)
    - SASA computation (biotite, antigen stripping, why it matters)
    - Statistical analysis (Mann-Whitney, bootstrap, permutation)
    - Ablations (list which ones you decided to include from Decision 1-3 above)

  RESULTS — one bullet per finding with the actual number:
    - Primary: AUC = ?, p = ?, CI = ?
    - Negative control: framework aromaticity AUC = ?
    - Null result(s): whichever you decided to include
    - Sensitivity analyses

  DISCUSSION:
    - Why might aromaticity predict toxicity? (the biological mechanism)
    - Limitations (be specific — not just "small sample size")
    - What should be done next

Day 6-7: Read the pre-registration
  Open PREREGISTRATION_aromaticity.md on GitHub
  (github.com/ArshIa-sHardware/tox-eval-bench → click the file)
  
  [ ] Answer: does your planned paper match what was pre-registered?
  [ ] If you changed scope: write exactly what changed and why
      Changes from pre-registration must be disclosed honestly in the paper

---

## WEEK 3 — RERUN (back on a computer, executing everything yourself)
### Goal: You ran every step. Every number came from code you executed.

Day 1 — Setup:
  [ ] Clone repo: git clone https://github.com/ArshIa-sHardware/tox-eval-bench.git
  [ ] Install dependencies: pip install -r requirements.txt
  [ ] Get PDB files — copy from external drive or re-download via scripts/download_sabdab.py
  [ ] Re-download FAERS quarterly files yourself from:
      fda.gov → Drugs → FAERS → FAERS Public Dashboard → download quarterly ASCII files
      This is the raw data. You process it yourself. You do not inherit processed results.

Day 2-3 — Core pipeline:
  [ ] Open WALKTHROUGH.ipynb. Run every cell yourself.
  [ ] Before each cell: say out loud what you expect
  [ ] After each cell: did the output match? If not, understand why before continuing
  [ ] Verify you reproduce: AUC = 0.708, p = 0.0083, CI = [0.549, 0.851]
  [ ] If numbers differ: stop and investigate. Do not move on.

Day 4 — Ablations (run whichever you decided on in Week 2):
  [ ] scripts/seq_vs_struct_ablation.py
  [ ] scripts/bfactor_controls.py
  [ ] scripts/aggregation_propensity.py
  [ ] ITsFlexible (if you decided to include it)
  For each: read the script before running it. Know what it does.

Day 5 — FAERS reprocessing:
  [ ] Run scripts/phase1_faers_ror.py on the fresh quarterly files you downloaded
  [ ] Verify you get the same ROR values as in faers_mab_ror.csv
  [ ] If they differ: investigate. FAERS updates quarterly so small differences are normal.
  This step proves the labels came from a process you ran, not inherited outputs.

Day 6-7 — Figures:
  [ ] Figure 1: strip plot of aromaticity by class (WALKTHROUGH.ipynb has the code)
  [ ] Figure 2: ROC curve with AUC marked
  [ ] Figure 3: summary table of all results

---

## WEEK 4 — WRITE
### Goal: Complete paper draft you can defend every sentence of.

Day 1: Methods (most factual section — write this first)
  Write in full sentences. Cite ANARCI, biotite, SAbDab, FAERS.
  Every step should be reproducible from your description alone.

Day 2: Results (report numbers, minimal interpretation)
  Every number must trace back to a specific cell or script output you ran.

Day 3: Discussion and Limitations
  Limitations must be specific. "The class-controlled result has n=12 confirmed
  non-IO antibodies and the CI straddles 0.5" is specific.
  "Small sample size" is not.

Day 4: Introduction and Abstract
  Write these last. Much easier once the rest exists.

Day 5: Read entire draft out loud
  If you stumble on a sentence: rewrite it.
  If you cannot explain a claim: either remove it or go understand it.

Day 6-7: Buffer. One other person reads it.

---

## AUGUST 16-20 — Submit
  [ ] Check which NeurIPS 2026 workshops posted CFPs (announced after July 11)
      Best targets: ML4H (Machine Learning for Health), AI4Science
  [ ] Submit to whichever fits and has an open deadline
  [ ] Fallback if August is too tight: RECOMB 2027 (deadline ~October 2026)

---

## The gate before each phase

Start Week 2 only after: you answered all 25 questions in your own words
Start Week 3 only after: you have your own written paper outline and scope decisions
Start Week 4 only after: you ran every cell and every number matches
Submit only after: you can explain every number in the abstract from memory
