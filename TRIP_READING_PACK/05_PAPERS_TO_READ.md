# The 4 Papers You Need to Read
# For each paper: what to read, what to skip, what to take away.

---

## Paper 1 — WHY CDR SURFACE CHEMISTRY MATTERS
### Chennamsetty et al. (2009) "Design of therapeutic proteins with enhanced stability"
### PNAS 106(29): 11937-11942

Link: https://www.pnas.org/doi/10.1073/pnas.0904191106

What to read: Abstract + Introduction (first 2 paragraphs) + Figure 1

What to skip: The detailed mutagenesis results, the specific antibody engineering.

What to take away:
- This paper introduced SAP (Spatial Aggregation Propensity) — a metric for measuring
  hydrophobic patches on protein surfaces
- Key idea: exposed hydrophobic patches on CDRs cause aggregation and non-specific binding
- This is the conceptual foundation for WHY surface chemistry of CDRs matters
- Our aromaticity metric is a simpler, more interpretable relative of SAP

Question to answer after reading:
  Why does a hydrophobic or aromatic patch on the CDR surface cause problems for a drug?

---

## Paper 2 — THE DATABASE OUR STRUCTURES COME FROM
### Dunbar et al. (2014) "SAbDab: the structural antibody database"
### Nucleic Acids Research 42(D1): D1140-D1146

Link: https://academic.oup.com/nar/article/42/D1/D1140/1064280

What to read: Abstract + first 3 paragraphs of Introduction + Table 1

What to skip: The technical details of the database schema, the web interface section.

What to take away:
- SAbDab is a curated database of all antibody crystal structures in the PDB
- It automatically annotates chains (which is VH, which is VL), CDR definitions, antigen info
- We downloaded our 49 crystal structures from SAbDab
- SAbDab uses IMGT numbering — a standardized numbering scheme so CDR positions
  mean the same thing across all antibodies

Question to answer after reading:
  What is SAbDab and why do we use it instead of downloading directly from the PDB?

---

## Paper 3 — THE FLEXIBILITY MODEL (produced a null result in our project)
### Spoendlin et al. (2025) "ITsFlexible: Predicting the conformational flexibility
### of antibody and TCR CDRs"
### bioRxiv preprint: https://doi.org/10.1101/2025.03.19.644119

What to read: Abstract only. Figure 1 (the overview schematic).

What to skip: Everything else. This is a complex ML paper.

What to take away:
- ITsFlexible is a published model that classifies whether a CDR3 loop is "flexible"
  (can adopt multiple shapes) or "rigid" (stays in one shape)
- We used this model to test the hypothesis that flexible CDRs might be more toxic
  (because flexible loops might bind more things non-specifically)
- Result: ITsFlexible score showed no association with toxicity. AUC ≈ 0.49 (random).
- This is a registered null result in our project — flexibility is NOT the answer.
- We did NOT train this model. We installed the pre-trained model and ran it on our
  49 antibodies (this is called "inference").

Question to answer after reading:
  What does ITsFlexible predict and what does our null result mean?

---

## Paper 4 — THE STRUCTURE PREDICTION MODEL (used in early exploratory phase)
### Abanades et al. (2024) "ABodyBuilder3: Improved and scalable antibody structure
### predictions"
### arXiv: https://arxiv.org/abs/2405.20863

What to read: Abstract only. Skip everything else.

What to take away:
- ABodyBuilder3 predicts the 3D structure of an antibody from its amino acid sequence
  (like AlphaFold, but specialized for antibodies)
- You ran this on Google Colab/GPU in the early exploratory phase to generate predicted
  structures for antibodies that don't have crystal structures in SAbDab
- IMPORTANT: The final results (confirmatory_features_v2.csv) use ONLY crystal structures.
  The predicted structures were exploratory and were SET ASIDE because predicted structures
  have less accurate SASA than measured crystal structures.
- You did NOT train this model. The model was trained by the Oxford Protein Informatics
  Group. You used their published weights to predict structures (this is called "inference").
  The GPU hours on Colab were for running inference, not training.

Question to answer after reading:
  What is ABodyBuilder3 and why don't we use its outputs in the final result?

---

## Additional context — papers you DON'T need to read but should know exist

Raybould et al. (2019) "Five computational developability guidelines for therapeutic
antibody profiling" PNAS — this paper is about antibody "developability" (how well a
drug will behave in manufacturing and clinical use). It includes aromaticity-related
metrics. Shows that the field already cares about CDR composition for practical reasons.
Our work connects to this by showing a statistical link to actual toxicity signals, not
just theoretical developability concerns.

Tiller & Tessier (2015) "Advances in antibody design" Annual Review — good overview of
why CDR properties matter. Optional background reading.
