---
name: project-strategy-pivot
description: Project restarted as Round 2 — user runs all experiments themselves with walkthrough notebook; NeurIPS 2026 workshop target (~Aug 20-29)
metadata:
  type: project
---

Round 2 of Tox-Eval Bench project. User correctly identified that Round 1 experiments were run by AI without user hands-on execution, creating reproducibility and defensibility gaps.

**Decision:** Use Round 1 pipeline as verified "spine." User reruns all experiments themselves via WALKTHROUGH.ipynb and scripts in VS Code, understanding each step before running it.

**Why:** User cannot defend results they didn't execute. Paper requires full ownership of every number.

**How to apply:** All future sessions should be step-by-step walkthroughs — explain before running, user runs the cell, discuss output. Do not run experiments on the user's behalf without explicit walkthrough mode.

**Timeline:** 
- Before trip (ends ~July 18): conceptual understanding only, backup
- Week 1 back (July 19-25): GitHub setup, run WALKTHROUGH.ipynb
- Week 2 (July 26 - Aug 1): rerun ablations
- Week 3 (Aug 2-8): literature + paper structure
- Week 4 (Aug 9-15): write paper
- Aug 16-20: buffer + submit

**Key files created this session:**
- PROJECT_MAP.md — plain-English project summary, pipeline, results, known issues
- WALKTHROUGH.ipynb — runnable notebook, top to bottom, one cell at a time
- TIMELINE.md — week-by-week plan with honest checkpoints

**NeurIPS workshop paper deadline:** ~Aug 20-29, 2026 (individual workshops announce after July 11)
**Fallback:** RECOMB 2027 (~Oct 2026 deadline) if August is too tight.
