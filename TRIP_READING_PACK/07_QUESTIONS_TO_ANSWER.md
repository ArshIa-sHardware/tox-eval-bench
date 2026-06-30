# Questions to Answer During Your Trip
# These are your checkpoints. Answer them in a Google Doc in your own words.
# Do not copy from the reading files. Paraphrase. If you can't, reread.

---

## Week 1 on trip — The Biology Foundation

Answer these without looking at the reading files (after you've read them):

1. What is an antibody drug? What does it do in the body?

2. What is the Fv region of an antibody? What are VH and VL?

3. What are CDRs? How many are there per antibody? What do they do?

4. What is the framework region and how is it different from the CDRs?

5. Name the three aromatic amino acids. What makes them "aromatic"?
   Why might they cause off-target binding if they're on the CDR surface?

6. What does SASA measure? Explain it in one sentence without using "SASA."

7. What is a crystal structure? How is it different from a predicted structure?
   (Hint: crystal = measured in a lab. Predicted = computed from sequence.)

---

## Week 2 on trip — The Data and Labels

8. Where do our 49 antibody crystal structures come from? (What database?)

9. What does "confirmed toxic" mean in our dataset? Where does this label come from?
   What is FAERS? What is ROR ≥ 2?

10. What does "clinically tolerated" mean? What are the criteria?

11. Why did we exclude IO drugs (like pembrolizumab, nivolumab) from the class-controlled
    analysis? (Hint: what kind of side effects do PD-1 inhibitors cause by design?)

12. How many antibodies are in the benchmark? How many confirmed, how many tolerated?

---

## Week 3 on trip — The Pipeline and Results

13. Walk through the pipeline in your own words. What are the 6 steps?
    Input → Step 1 → Step 2 → ... → Output (exp_aromatic_frac)

14. Why do we strip the antigen before computing SASA?
    What would happen to the result if we didn't?

15. What is ANARCI and what problem does it solve?
    (Hint: why can't we just use residue numbers directly from the PDB file?)

16. What does AUC = 0.708 mean in plain English?
    Use this sentence: "If I randomly pick one drug from each group..."

17. What does p = 0.0083 mean? Why do we care that it's less than 0.05?

18. What is a bootstrap confidence interval? Why is [0.549, 0.851] a good result?

19. What is Cliff's delta? Our value was 0.416. What does that mean?

---

## Week 4 on trip — The Models and Contributions

20. What is ITsFlexible? What did it predict? What was the result in our project?
    Did WE train ITsFlexible? (Answer: no. We used it for _________.)

21. What is ABodyBuilder3? What did it do in our project?
    Are those predicted structures in the final result? Why or why not?

22. What is SAP (Spatial Aggregation Propensity)? What happened to our SAP result
    when we fixed the chain detection bug? (Hint: AUC went from 0.733 to 0.627)

23. What are B-factors? What did we find about CDR B-factors?
    Why is this finding called the "B-factor inversion"?

24. What are the TWO main honest limitations of this study?
    (Be specific — don't just say "small sample size")

25. What are the THREE contributions of this paper to the field?
    (Hint: benchmark, finding, null results)

---

## Final check — explain the project in 3 minutes

Before you return home, try this:

Set a 3-minute timer. Explain the project out loud to yourself or to someone nearby
(doesn't matter if they understand biology). Cover:
- What is the question?
- What did you measure?
- What did you find?
- How confident are you?
- What are the limitations?

If you run out of things to say before 3 minutes, go back and reread.
If you go over 3 minutes with no trouble, you are ready to run the code.
