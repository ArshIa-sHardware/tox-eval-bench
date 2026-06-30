# Project Timeline — Tox-Eval Bench Round 2
# Goal: paper ready to submit by ~August 20, 2026
# Today: June 29, 2026

---

## BEFORE YOUR TRIP (June 29 – July 4, ~5 days)
### Goal: Back up everything. Understand the project at a conceptual level.

Day 1 (today):
  [ ] Read PROJECT_MAP.md top to bottom. No code. Just read.
  [ ] Back up the entire /Independent_Research folder to external drive or Google Drive.
      This is 6.7GB. Do not skip this. It cannot be regenerated easily.
  [ ] Answer these 3 questions out loud:
      - What is exp_aromatic_frac and why does it matter?
      - Where do the toxicity labels come from?
      - What did the Colab / ABodyBuilder3 actually do?

Day 2:
  [ ] Watch ONE 10-minute YouTube video on "antibody structure" (search: "antibody structure
      explained" or "what is an antibody immunology"). Just to get the visual.
  [ ] Read ONLY the abstract + introduction of Chennamsetty 2009 (SAP paper).
      You are not reading it for detail. You are reading to understand why CDR surface
      chemistry matters for drug behavior.

Day 3:
  [ ] Open WALKTHROUGH.ipynb in VS Code. Read Parts 0, 1, and 2 (no code yet).
  [ ] Write in your own words (not copied): what is exp_aromatic_frac?
      If you cannot write it in 3 sentences, reread Part 1.

Day 4:
  [ ] Read the abstract of SAbDab paper (Dunbar 2014). Understand what the database is.
  [ ] Read the abstract of ITsFlexible (Spoendlin 2025). Understand what it predicts.
  [ ] Read the abstract of ABodyBuilder3 (Abanades 2024). Confirm: you ran inference, not training.

Day 5 (before trip):
  [ ] Ensure the backup is complete.
  [ ] Leave a note/doc with: what session you are on, where you stopped, what's next when you return.

---

## YOUR TRIP (approx. July 5 – July 18, ~2 weeks)
### Goal: No code. Mental understanding only.

During the trip (on phone or printed):
  [ ] Reread PROJECT_MAP.md
  [ ] Think about: what is the story of this project in 3 sentences?
      Who cares about this? What does it add that didn't exist before?
  [ ] Think about: what are the two honest limitations you would tell a reviewer?

This is not wasted time. Understanding without code is real understanding.

---

## WEEK 1 BACK (July 19 – July 25)
### Goal: Set up clean GitHub repo. Run WALKTHROUGH.ipynb yourself, every cell.

Day 1:
  [ ] Create a new GitHub repository (private for now). Name: tox-eval-bench
  [ ] Initialize git in /Independent_Research: git init
  [ ] Create .gitignore that excludes data/sabdab/pdb_files/ (6.3GB, too large)
  [ ] Push all code + data/tox_eval_bench/ + scripts/ + notebooks to GitHub
  [ ] Verify someone else could clone it and see the structure

Day 2-3:
  [ ] Open WALKTHROUGH.ipynb. Run EVERY CELL yourself. Do not paste output — run it.
  [ ] For each cell: before running, say out loud what you expect the output to be.
      After running: was it what you expected? If not, understand why.
  [ ] Pay special attention to the STEP 4 cell (computing exp_aromatic_frac manually
      for adalimumab). Watch it compute the number you've been looking at in the CSV.

Day 4:
  [ ] Run scripts/cdr_structural_patches.py yourself in a terminal.
      Watch it process each of the 49 antibodies. Read the printed output.
      Understand what "ok adalimumab aromatic=0.241" means.

Day 5:
  [ ] Run the confirmatory statistics (Part 4 of WALKTHROUGH.ipynb).
      You should reproduce: AUC=0.708, p=0.0083, CI=[0.549, 0.851]
      If you get different numbers, stop and investigate — don't proceed.

---

## WEEK 2 BACK (July 26 – August 1)
### Goal: Understand and re-run each ablation. Understand what each result means.

Day 1: seq_vs_struct_ablation.py
  [ ] Read the script top to bottom before running it.
  [ ] Identify: what is the input? What is the output? What question does it answer?
  [ ] Run it. Write down in your own words what the result means.

Day 2: aggregation_propensity.py (SAP)
  [ ] Read, understand, run.
  [ ] Key question: why did the SAP result change from v1 to v2? (chain detection fix)

Day 3: bfactor_controls.py
  [ ] Read, understand, run.
  [ ] Key question: what does "CDR/FW ratio < 1" mean physically?

Day 4: Sensitivity analyses
  [ ] Run the missing-CDR exclusion sensitivity (in WALKTHROUGH.ipynb Part 5).
  [ ] Run the class-controlled (non-IO) version.
  [ ] For each: does the result hold? Write your honest assessment.

Day 5: Review and organize
  [ ] Make sure all output CSVs are regenerated and match the ones already saved.
  [ ] Make sure GitHub is updated with all scripts.
  [ ] Write a README.md that explains how to reproduce everything from a fresh clone.

---

## WEEK 3 BACK (August 2 – August 8)
### Goal: Understand the surrounding literature. Draft the paper structure.

Day 1-2: Literature (do NOT read whole papers — abstract + intro + key figure only)
  [ ] Find 3-5 papers that previously studied antibody drug toxicity computationally.
      Search: "antibody drug polyreactivity CDR", "antibody aggregation propensity prediction",
      "therapeutic antibody developability structure"
  [ ] For each: what did they find? How does our work relate?

Day 3: Paper structure
  [ ] Draft the section headers and 2-3 bullet points per section (not full sentences yet):
      - Abstract
      - Introduction (why does this matter? what gap does it fill?)
      - Methods (how did we build the benchmark? how did we compute aromaticity?)
      - Results (primary finding, null results, controls)
      - Discussion (what does it mean? what are the limitations? what's next?)

Day 4-5: Methods section (first section to write — most factual, least interpretation)
  [ ] Write the methods in full. Describe exactly what you did. Cite ANARCI, biotite,
      SAbDab, ITsFlexible, ABodyBuilder3. Reference the pre-registration.

---

## WEEK 4 BACK (August 9 – August 15)
### Goal: Write the paper. Make 3 figures.

Day 1: Figures
  [ ] Figure 1: strip plot of aromaticity by class (already in WALKTHROUGH.ipynb)
  [ ] Figure 2: ROC curve with AUC annotation
  [ ] Figure 3: summary table of all results (primary + nulls + controls)

Day 2-3: Results section
  [ ] Write what you found. State numbers precisely. Use the exact format:
      "AUC = 0.708 (95% CI [0.549, 0.851], Mann-Whitney p = 0.0083)"
  [ ] For every number: know which line of which script produced it.

Day 4: Discussion + Limitations
  [ ] What does the result mean biologically?
  [ ] What are the two honest limitations (IO class control, missing CDR residues)?
  [ ] What should be done next?

Day 5: Introduction + Abstract
  [ ] Write last. Introduction should explain: why antibody toxicity matters,
      why existing approaches don't solve it, what this paper contributes.

---

## AUGUST 16 – 20: Buffer + submission
  [ ] Read the full draft out loud. Fix anything you cannot explain.
  [ ] Get one other person to read it (doesn't have to be a biologist).
  [ ] Submit to the NeurIPS 2026 workshop when CFPs open (expected mid-August).

---

## Checkpoints — honest gates before moving forward

Before running any code:
  Can you explain exp_aromatic_frac in 3 sentences without notes? If no → reread Part 1.

Before writing the paper:
  Can you answer all 8 questions at the end of WALKTHROUGH.ipynb without looking?
  If no → run the notebook again and look at each cell's output more carefully.

Before submitting:
  Can you explain every number in the abstract from memory?
  If a reviewer asked "what does chain H in adalimumab's PDB correspond to?" — do you know?
  If no → do not submit yet.
