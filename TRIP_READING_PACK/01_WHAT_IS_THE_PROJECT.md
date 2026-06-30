# What Is This Project?

---

## The problem this project solves

Every year, new antibody drugs are approved by the FDA. Some of them cause serious side
effects — liver damage, dangerous immune reactions, off-target toxicity. Others are used
safely for decades. When a new drug is being developed, nobody can look at its structure
and confidently say "this one will cause problems."

This project asks: is there a measurable structural feature — something you can calculate
from the 3D shape of the drug molecule — that separates the drugs that caused documented
side effects from the ones that didn't?

---

## What we did, in 6 sentences

1. We collected 49 FDA-approved antibody drugs that have published crystal structures.
2. We labeled each one: "confirmed toxic" (has a documented adverse event signal in the
   FDA database) or "clinically tolerated" (safe for 5+ years, no signal).
3. For each drug, we took its 3D crystal structure file and measured one number: what
   fraction of the drug's binding surface is covered by aromatic amino acids.
4. We compared that number between the toxic group and the tolerated group.
5. We found that toxic drugs have significantly higher CDR aromatic surface exposure
   (AUC = 0.708, p = 0.008).
6. We also tested CDR flexibility as an alternative hypothesis — it showed no signal.

That is the entire project.

---

## What an antibody looks like

Imagine the letter Y.

    |   |
    |   |
     \ /
      |
      |

- The two TIPS of the Y are where the drug grabs its target. This is called the Fv region.
- The STEM of the Y handles immune signaling. This is the Fc region.
- We only care about the TIPS.

Each tip has two protein chains:
- VH = Variable Heavy chain
- VL = Variable Light chain

Together VH + VL form one "Fv" (variable fragment). This is the business end of the drug.

---

## What CDRs are

Inside each VH and VL, there are 3 small loops that stick out and grab the target.
These are called CDRs: Complementarity-Determining Regions.

VH has: H1, H2, H3 (3 loops)
VL has: L1, L2, L3 (3 loops)
Total: 6 CDR loops per antibody.

Everything else in the VH and VL is called the FRAMEWORK — it is just scaffolding that
holds the CDR loops in the right position.

The CDRs are what we measure. Not the framework, not the Fc stem. Just the 6 CDR loops.

---

## What aromatic amino acids are

Proteins are made of amino acids — 20 types, like letters in an alphabet. Three of them
have flat, ring-shaped side chains. They are called AROMATIC:

- F = Phenylalanine (one flat ring)
- W = Tryptophan (two flat rings fused together — the biggest aromatic)
- Y = Tyrosine (one ring with an OH group)

Why do these matter? Aromatic rings are chemically "sticky." They can form weak bonds
with many different surfaces (this is called pi-stacking or van der Waals interactions).
If an antibody's CDR surface is covered in these sticky rings, the drug might accidentally
grab onto proteins it wasn't designed to grab — causing off-target side effects.

---

## What SASA means

SASA = Solvent Accessible Surface Area

Imagine the drug molecule as a lumpy ball. Now roll a tiny marble (representing a water
molecule, radius 1.4 Å) across the surface. The area that the center of the marble traces
is the SASA.

If an amino acid is buried deep inside the protein: SASA ≈ 0 (the marble can't reach it)
If an amino acid is sticking out on the surface: SASA is large

We use SASA because a BURIED aromatic residue cannot interact with anything — it's
surrounded by other protein atoms. Only a SURFACE-EXPOSED aromatic residue can cause
non-specific binding. So we weight aromatic residues by how exposed they are.

---

## The one number at the center of everything

    exp_aromatic_frac = (sum of SASA for F, W, Y residues in CDR loops)
                        ÷ (sum of SASA for ALL residues in CDR loops)

This is a fraction between 0 and 1.
- 0.0 = no exposed aromatic residues in the CDRs (very unusual)
- 1.0 = the entire CDR surface is aromatic (impossible in practice)
- 0.25 = 25% of the CDR surface is aromatic residues

Our confirmed-toxic drugs had a median of 0.292.
Our tolerated drugs had a median of 0.221.

That difference — 0.292 vs 0.221 — is the core finding.

---

## Where the toxicity labels come from

FAERS = FDA Adverse Event Reporting System. When a doctor or patient notices a side
effect from a drug, they report it to the FDA. These reports go into FAERS.

We used a metric called ROR = Reporting Odds Ratio.
- ROR > 2 means: this drug is reported for this side effect more than twice as often
  as you would expect if the drug had nothing to do with it.
- We required: ROR ≥ 2, at least 3 reports, χ² ≥ 4 (a measure of statistical reliability)

"Confirmed toxic" = meets those thresholds in FAERS.
"Clinically tolerated" = approved ≥ 5 years, no FAERS signal, no relevant black box warning.

This labeling was done completely separately from the structural analysis. The labels
don't know about aromaticity. That's important — it means we can't have accidentally
picked aromatic drugs to label as toxic.

---

## What we contributed

1. A BENCHMARK: 49 antibodies, labeled, with verified crystal structures and chain
   assignments. This benchmark didn't exist in this form before. Others can use it
   to test other hypotheses.

2. A FINDING: CDR aromaticity is statistically associated with toxicity signals.
   First time this specific structural metric has been shown to have this association.

3. NULL RESULTS: CDR flexibility (tested with ITsFlexible) does NOT predict toxicity.
   CDR B-factors are a broken proxy for flexibility. SAP (a different surface metric)
   is not significant after rigorous chain detection. Null results are also contributions
   — they tell the field what NOT to pursue.
