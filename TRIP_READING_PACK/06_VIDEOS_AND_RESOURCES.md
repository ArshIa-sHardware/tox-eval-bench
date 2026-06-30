# Videos and Web Resources
# Watch/read these in order. Each is short. Together they build the foundation.

---

## BLOCK 1 — What is an antibody? (watch first, ~30 min total)

1. "Antibody Structure" by Andrey K (YouTube, ~8 min)
   Search: "antibody structure VH VL CDR explained"
   What to understand: the Y shape, the Fv region, what CDRs look like physically.

2. "How do monoclonal antibodies work?" by Kurzgesagt or similar (YouTube, ~8 min)
   Search: "how do antibody drugs work monoclonal"
   What to understand: how engineered antibody drugs target specific proteins.

3. Khan Academy: "Antibodies" (free, khanacademy.org)
   Search on their site: "antibodies immunology"
   Read the text explanation — it's very clear on CDR function.

---

## BLOCK 2 — What is protein structure? (~20 min total)

1. "Protein Structure — Primary Secondary Tertiary Quaternary" (YouTube, any version, ~10 min)
   What to understand: proteins are chains of amino acids that fold into 3D shapes.
   The 3D shape determines what the protein does.

2. "What is a crystal structure / X-ray crystallography" (YouTube, ~5 min)
   Search: "x-ray crystallography explained simply"
   What to understand: crystal structures are how scientists measure the exact 3D position
   of every atom in a protein. This is where our PDB files come from.

3. RCSB PDB website: rcsb.org — search "adalimumab" and click on "6CR1"
   Click "3D View" to see the actual 3D structure of adalimumab rotating in your browser.
   Then look at "Macromolecules" tab — you will see chains H and L listed.
   This is the real data we used.

---

## BLOCK 3 — What is amino acid chemistry? (~15 min total)

1. "Amino acids — the 20 amino acids" (YouTube, any clear one, ~10 min)
   What to understand: there are 20 amino acids. Each has a different shape/chemistry.
   Focus on: which ones are aromatic (F, W, Y), which are hydrophobic, which are charged.

2. Wikipedia: "Aromatic amino acid" — read just the intro paragraph
   What to understand: what makes an amino acid "aromatic" (the flat ring structure).

---

## BLOCK 4 — What is statistics? (specifically what we used) (~30 min total)

1. "AUC-ROC curve explained" (YouTube, search that exact phrase, ~10 min)
   What to understand: AUC = how well a score separates two groups.
   0.5 = random, 1.0 = perfect. Our AUC = 0.708.

2. "Mann-Whitney U test explained simply" (YouTube, ~8 min)
   What to understand: tests whether two groups have different medians.
   p-value < 0.05 = statistically significant difference.

3. "Bootstrap confidence intervals" (YouTube or StatQuest, ~10 min)
   Search: "StatQuest bootstrap"
   What to understand: resample your data many times to see how stable your result is.
   If the CI lower bound is above 0.5, the result is reliable.

---

## BLOCK 5 — What is the FDA adverse event database? (~10 min)

1. FDA website: "FDA Adverse Event Reporting System (FAERS) Public Dashboard"
   Go to: fis.fda.gov/sense/app/95239e26-e0be-42d3-a703-f28852aa8b57/sheet/...
   Or just search: "FDA FAERS public dashboard"
   Type in "adalimumab" and see what kinds of adverse events are reported.
   This gives you direct intuition for what the labels in our dataset mean.

2. "What is the Reporting Odds Ratio" — search this phrase on any medical statistics site.
   What to understand: ROR = how much more often a drug is reported for a side effect
   than expected. ROR > 2 = the drug appears twice as often as expected.

---

## BLOCK 6 — Read these two web articles (optional but useful)

1. "What makes a good antibody drug" — search: "antibody developability overview"
   Several review articles or pharma company blog posts explain this well.
   What to understand: drugs need to be not just effective but also manufacturable,
   stable, and non-toxic. CDR surface properties affect all of these.

2. "Polyreactivity in antibodies" — search: "antibody polyreactivity off-target"
   What to understand: some antibodies bind to many targets non-specifically.
   This is called polyreactivity and is associated with CDR surface chemistry.
   Aromaticity may contribute to polyreactivity — this is the proposed mechanism
   for why our finding makes biological sense.

---

## Notes for using a browser AI during your trip

When you read something confusing in the project files, open Claude.ai or ChatGPT and ask:

"I am reading a research paper about antibody drug toxicity. I don't understand [X].
Can you explain it simply? I have intermediate knowledge of machine learning but I am
new to structural biology and drug safety."

Good questions to ask a browser AI:
- "Explain SASA (solvent accessible surface area) like I'm a computer science student"
- "What is IMGT numbering and why do antibody researchers use it?"
- "Why would aromatic amino acids on an antibody surface cause toxicity?"
- "What is the difference between training a model and running inference on a pre-trained model?"
- "Explain what a crystal structure PDB file actually contains"
- "What is the difference between statistical significance (p-value) and effect size (AUC)?"
