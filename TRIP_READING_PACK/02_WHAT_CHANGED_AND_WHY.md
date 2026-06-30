# What Changed From the Original Plan — And Why
# Read this FIRST, before anything else in the reading pack.
# Written June 2026.

---

## The one-paragraph version

You started with an ambitious plan to build an AI system that designs new antibody drugs,
runs them through a panel of AI "agents" that debate safety and efficacy, and outputs a
clinical report. What you ended up with is something much smaller and much more honest:
a statistical benchmark that asks a single question — do antibodies with more aromatic
amino acids on their surface get reported for toxicity more often in FDA data? The answer
appears to be yes. That is the paper. This document explains every step of how you got
from Point A to Point B.

---

## PART 1 — What the original plan actually was

Your original proposal had five moving pieces:

**Piece 1: A 4D generator**
A machine learning model that takes a viral target (like the COVID spike protein) and
generates thousands of brand-new antibody candidates to fight it. "4D" means it generates
not just one static shape but a whole ensemble of shapes the antibody could wiggle between
— because proteins aren't rigid, they flex.

**Piece 2: A Physicist Agent**
An AI that takes each generated antibody and asks: does it actually bind to the target?
It would compute something called ΔG (delta-G, Gibbs free energy) — a physics number that
tells you how tightly two molecules stick together. Lower ΔG = tighter binding = better drug.

**Piece 3: A Toxicologist Agent**
An AI that cross-references the generated antibody sequence against human gene expression
data (from databases called GTEx and the Human Protein Atlas) to predict whether the
antibody would accidentally bind to healthy human tissue. This is called off-target binding
or cross-reactivity, and it's why drugs fail in clinical trials.

**Piece 4: A Lead Scientist Agent**
An AI referee that listens to the Physicist and Toxicologist debate and makes the final
call: approve this antibody, reject it, or force the generator to mutate specific amino
acids to fix the toxicity problem.

**Piece 5: A Generative Pre-Clinical Report**
A vision-language model (like a multimodal AI) that produces a human-readable report with
3D images and highlighted "danger zones" — essentially an AI radiologist's report for
a drug candidate.

This is a genuinely exciting idea. It is also, for a high school student working alone,
probably 3-5 years of PhD-level work. Here is what happened when you tried to build it.

---

## PART 2 — What actually happened, step by step

### Step 1: You tried to build the 4D generator (Flow4D)

You trained a model called Flow4D on Google Colab. Flow matching is a real technique in
machine learning — instead of generating outputs all at once, you learn a smooth "flow"
from random noise to a realistic structure. Think of it like learning to sculpt: instead
of magically producing a finished statue, you learn each small step of the carving process.

**What you trained it on:** CDR loop structures from SAbDab (the structural antibody database).
CDRs are the 6 loops at the tips of an antibody that actually touch the target — they're
the "fingers" of the antibody. You trained Flow4D to learn the distribution of realistic
CDR loop shapes.

**What it can do:** Given a starting CDR sequence, it can generate multiple plausible 3D
conformations — multiple shapes that CDR could take. This is the "4D ensemble" idea:
one antibody, many possible shapes, representing its natural flexibility.

**What it cannot do:** It cannot design a new antibody from scratch. It cannot target a
specific virus. It is not connected to any toxicity analysis. It generates shapes for
CDRs you already have, not new CDRs for targets you specify.

**Why didn't you extend it?** Extending Flow4D into a full de novo antibody designer would
require: (a) training data on target-antibody pairs (which is scarce and proprietary),
(b) a way to evaluate whether generated candidates actually bind (requires expensive
molecular dynamics simulation or wet-lab experiments), and (c) compute resources far
beyond a Colab GPU. You hit a wall.

**Current status:** Flow4D is trained. The weights are saved. It is not used in the final
paper results. It is an orphan — real work that doesn't yet connect to anything.

---

### Step 2: You tried to use ABodyBuilder3 for structure prediction

The original plan assumed you could generate antibody sequences and then predict their
3D structures using a model like ABodyBuilder3 (like AlphaFold but specialized for
antibodies, built by the Oxford Protein Informatics Group).

You ran ABodyBuilder3 on Colab for a set of antibodies that didn't have crystal structures
in SAbDab.

**What went wrong:** Predicted structures are less accurate than crystal structures, especially
in the CDR loops. When you computed SASA (the surface area metric at the core of your
analysis) on predicted structures vs. crystal structures, the predicted ones gave noisy,
unreliable numbers. The SASA values were all over the place because the predicted CDR loop
conformations were uncertain. You ran the statistics on predicted structures early on and
got an "AUC of 0.54" — barely better than random. This is what "the 0.54 collapse on
predicted structures" means in your memory files.

**What does AUC 0.54 mean in plain English?** Imagine you randomly pick one toxic antibody
and one tolerated antibody. You ask: does the toxic one have higher aromaticity? AUC = 0.54
means the answer is "yes" only 54% of the time — barely better than flipping a coin (50%).
That's not a useful signal.

**What you did:** You set aside the predicted structures entirely. The final analysis uses
only the 49 antibodies with real crystal structures (measured in a lab, atom positions
verified by X-ray crystallography). Those gave AUC = 0.708 — the toxic antibody has
higher aromaticity 70.8% of the time when you randomly compare pairs. That's meaningful.

---

### Step 3: You tried to use ITsFlexible (the flexibility hypothesis)

The original plan hypothesized that flexible CDR loops might cause toxicity — because a
flexible loop can flop around and accidentally bind to things it shouldn't. This is a
reasonable biological hypothesis.

ITsFlexible is a published model (by the Spoendlin group, 2025) that classifies CDR loops
as "flexible" or "rigid" based on their sequence. You ran it on your 49 antibodies.

**What happened:** The result was AUC ≈ 0.49. Worse than a coin flip. Flexibility, as
measured by ITsFlexible, has no statistical relationship to clinical toxicity in your
dataset.

**What does this mean?** It means the original intuition — "flexible CDRs cause toxicity" —
is probably wrong, or at least not detectable with this dataset. This is called a null
result. It's not a failure. It's an honest finding. You'll report it in the paper: "We
tested flexibility and found no association."

**Important:** You did NOT train ITsFlexible. You installed their published model and ran
it on your antibodies. The GPU time on Colab for this was "inference" — feeding inputs
through someone else's trained model, not training your own.

---

### Step 4: You tried to use SAP (Spatial Aggregation Propensity)

SAP is a published metric from 2009 (Chennamsetty et al.) that measures hydrophobic
patches on a protein surface. It's a more complex version of what you ended up measuring.
You tried to compute SAP for your antibodies as an additional feature.

**What went wrong:** A bug in the chain detection code. Antibodies have two protein chains:
the heavy chain (VH) and the light chain (VL). The script was accidentally analyzing the
wrong chains for some antibodies — like trying to measure the texture of someone's left
hand by looking at their right foot. When you fixed the chain detection (using
verified_chain_map.json), SAP went from AUC = 0.733 (seemingly great) to AUC = 0.627
(not statistically significant after multiple testing correction).

**What does "not statistically significant after multiple testing correction" mean?**
You ran 13 different tests on your dataset — 13 different features. When you run 13 tests,
you'd expect roughly 1 to look significant just by chance even if nothing is real. The
Benjamini-Hochberg correction adjusts your threshold to account for this. SAP didn't
survive that correction. Aromaticity did.

---

### Step 5: You tried to use GTEx transcriptomics for the Toxicologist Agent

GTEx (Genotype-Tissue Expression) is a massive database of which genes are active in
which human tissues. The original plan was to use this to check if a generated antibody
would cross-react with healthy human tissue.

**What happened:** The GTEx data was downloaded (it's huge — gigabytes of files). But the
connection between "antibody sequence" and "gene expression cross-reactivity" is not a
solved problem. There is no established method that takes an antibody and outputs a
reliable cross-reactivity score using GTEx. The Toxicologist Agent as described in the
proposal would require building this method from scratch — which is a research problem
in itself, not a tool you can just plug in.

**What you did:** The GTEx files stayed on your hard drive, unused. The toxicity labels
in your final benchmark came from FAERS instead — the FDA's adverse event reporting
system, which tracks real reports from doctors and patients about drug side effects. This
is ground truth from real clinical use, not a prediction from a database.

---

### Step 6: You abandoned the multi-agent debate framework

The Physicist / Toxicologist / Lead Scientist agent debate never got built. Here's why
in plain English: to build this properly, you need:

1. A working generator (Flow4D works but doesn't generate new targets)
2. A binding energy calculator (requires molecular dynamics software like Rosetta or
   AutoDock — complex, compute-heavy, outside your setup)
3. A validated cross-reactivity predictor (doesn't exist off-the-shelf)
4. An orchestration layer to run the three agents in a loop

Each of these is a substantial independent project. Without pieces 1-3, piece 4 has
nothing to orchestrate.

---

### Step 7: What you actually built instead

Without any of the above pieces working as planned, you still had:
- 49 antibodies with real crystal structures from SAbDab
- Toxicity labels from FAERS that you curated yourself
- A hypothesis: do the aromatic amino acids on CDR surfaces predict toxicity?
- A metric: SASA-weighted fraction of F, W, Y residues (aromatic amino acids) on CDR loops
- A statistical test to check if toxic antibodies have more surface aromaticity than
  tolerated antibodies

You built a pipeline to compute that metric correctly (which turned out to require fixing
several bugs — antigen stripping, chain detection, CDR identification via ANARCI) and
ran the statistics. The result held up.

This is called a "benchmark paper." You didn't build the drug design system. You built
the evaluation dataset and showed that one structural feature (CDR aromaticity) carries
a real statistical signal about clinical toxicity. That is a concrete, reproducible
contribution — and it's what the original plan called "Tox-Eval Bench" in the Datasets
section. You built the eval set.

---

## PART 3 — The key concepts you need to understand

### What is SASA?
Solvent Accessible Surface Area. Imagine rolling a water molecule (a sphere of radius
1.4 Ångströms) across the surface of a protein. Every point on the protein's surface
that the water molecule can touch is "solvent accessible." SASA measures the total area
of that contact surface for each atom.

Why it matters: only atoms on the surface interact with other molecules. An aromatic
amino acid buried deep inside the protein does nothing. An aromatic amino acid with high
SASA is on the surface where it can interact with other proteins — including healthy
human tissue it shouldn't touch.

### What is an aromatic amino acid?
Three of the 20 amino acids have a flat carbon ring structure: Phenylalanine (F),
Tryptophan (W), and Tyrosine (Y). The ring is called an "aromatic" ring. These are
stickier and more hydrophobic than most other amino acids. On the surface of a CDR,
they can make "stacking" interactions with other flat surfaces — which can cause the
antibody to grab onto things it wasn't designed to grab.

### What is the CDR vs. the framework?
An antibody variable domain has two parts: the CDRs (Complementarity Determining Regions)
— 6 loops (3 on VH, 3 on VL) that actually touch the target — and the framework, which
is the structural scaffold that holds the CDRs in position. You only measure aromaticity
on the CDR surface, not the framework. The framework aromaticity was used as a negative
control: if the effect is real, it should be specific to CDRs, not framework. Framework
aromaticity showed AUC ≈ 0.55. CDR aromaticity showed AUC = 0.708. That specificity
matters.

### What is IMGT numbering?
Antibodies from different species, engineered in different labs, all have slightly different
lengths in their CDR loops. If antibody A has 12 residues in CDR-H1 and antibody B has
15, the residue at position 30 in A is not the same "biological position" as position 30
in B. IMGT is a standardized numbering scheme that aligns all antibodies to the same
positions regardless of length, so position 31 always means the same thing. ANARCI is
the software that does this alignment. Without it, comparing CDR residues across 49
antibodies would be comparing apples to oranges.

### What is a Mann-Whitney test?
You have two groups: 18 confirmed toxic antibodies and 31 clinically tolerated antibodies.
Each has an aromaticity score. The Mann-Whitney test asks: are the aromaticity scores
in the toxic group systematically higher than in the tolerated group? It doesn't assume
a normal distribution (unlike a t-test). It works by ranking all 49 scores together and
checking whether the toxic group's ranks are clustered higher.

### What is AUC?
Area Under the ROC Curve. The ROC curve plots: if I use aromaticity as a classifier
(above threshold X = predict toxic), how does the true positive rate trade off against
the false positive rate as I vary X? AUC summarizes this tradeoff into one number.
AUC = 0.5 means random (no predictive value). AUC = 1.0 means perfect. AUC = 0.708
means: if you randomly pick one toxic and one tolerated antibody, the toxic one will
have higher aromaticity 70.8% of the time.

### What is a p-value?
p = 0.0083 means: if there were truly no difference between toxic and tolerated antibodies
(the "null hypothesis"), the chance of seeing a result this extreme just by random chance
is 0.83%. That's very unlikely. Convention says p < 0.05 is "statistically significant."

### What is a confidence interval?
CI = [0.549, 0.851] means: the true AUC is probably between 0.549 and 0.851. This was
computed by bootstrap resampling — randomly re-drawing your 49 antibodies (with
replacement) 50,000 times and computing AUC each time. The range captures the middle
95% of those 50,000 values. The lower bound (0.549) is above 0.5, which means even in
the worst-case resample, the result is still better than random.

---

## PART 4 — What the original plan got right (and why it's still valuable as a vision)

The original plan correctly identified:

1. **The right problem.** Off-target toxicity is genuinely a major reason drugs fail.
   Over 90% of drugs that enter clinical trials fail, and toxicity is a leading cause.

2. **The right biological intuition.** CDR surface chemistry (aromaticity, hydrophobicity)
   is a plausible driver of cross-reactivity. Your result supports this.

3. **The right evaluation strategy.** Using real clinical outcome data (FAERS) instead
   of in silico predictions as ground truth. This is what makes your benchmark honest.

4. **The right framing.** "Tox-Eval Bench" as an evaluation dataset for the agentic
   system is exactly what you built. The difference is: you built the evaluation set
   and showed it's useful. The agentic system it was meant to evaluate doesn't exist yet.

The original plan is not wrong. It's just a 5-year project, not a 6-month one. What
you have now is the first publishable piece of it.

---

## PART 5 — The honest list of what exists vs. what was planned

| Original Component | Status | What exists instead |
|---|---|---|
| 4D Flow Matching antibody generator | Partial | Flow4D generates CDR conformations for existing antibodies. Does not design new ones. |
| Physicist Agent (binding ΔG) | Not built | Nothing. No binding calculation was run. |
| Toxicologist Agent (GTEx cross-reactivity) | Not built | FAERS-derived toxicity labels used instead. |
| Lead Scientist Agent (debate + decision) | Not built | Nothing. |
| Generative Pre-Clinical Report | Not built | Nothing. |
| Tox-Eval Bench (the evaluation dataset) | Complete | 49 crystal structures, FAERS labels, aromaticity features. This is the paper. |
| Multi-agent retrospective validation | Not built | Replaced by statistical analysis (Mann-Whitney, AUC, bootstrap CI). |
| GTEx transcriptomics integration | Not built | GTEx files downloaded, never used. |

---

## PART 6 — The decision you need to make in Week 2

**Flow4D:** You trained a real model. The weights exist. It generates CDR loop ensembles.
Should it be in this paper?

Arguments for including it: it's real work you did, it connects to the "4D" angle of the
original plan, it shows you can train generative models.

Arguments against: it's not connected to the toxicity result. The paper's finding is about
aromaticity measured on crystal structures. Flow4D didn't contribute to that finding.
Including it without a clear connection muddies the story and invites reviewer questions
you can't answer (e.g., "how does the generated ensemble aromaticity compare to the
crystal aromaticity?").

This is genuinely your call. There is no right answer. But you need to make a decision
and be able to defend it.

---

## Summary: what changed and why, in four sentences

You started wanting to build a full AI drug design pipeline. Each component either hit
a fundamental technical barrier (generating new antibodies requires data and compute you
don't have), wasn't a solved problem you could plug in (GTEx cross-reactivity), or
produced unreliable results when tried (predicted structures, SAP with the chain bug).
What survived was the evaluation layer: a clean dataset of 49 antibodies with verified
crystal structures, real FAERS toxicity labels, and a structural feature (CDR aromaticity)
that shows a statistically significant difference between toxic and tolerated drugs.
That is a real contribution, it is reproducible, and it is publishable.
