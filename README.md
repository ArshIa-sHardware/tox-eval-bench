# Tox-Eval Bench

A small structural bioinformatics study. Question: **do antibody drugs that carry safety signals in the FDA adverse event database have more aromatic amino acids exposed on their binding loops?**

Built by Arshia Sharda. Some commits show the git name "Irene" because they were made on a shared computer; `.mailmap` maps that name to Arshia Sharda for display. History is unchanged.

## What was measured

For 49 approved antibody drugs with published crystal structures, one number was computed per drug:

```
exp_aromatic_frac = surface area of aromatic residues (F, W, Y) in the CDR loops
                    / total surface area of the CDR loops
```

CDRs are the six loops at the tip of an antibody that grab its target. Surface area (SASA) comes from `biotite`. Chain and CDR numbering comes from ANARCI. Labels come from the FDA adverse event reporting system (FAERS): 18 drugs "confirmed" (signal found), 31 "tolerated". The rules were written down before the final test, see `PREREGISTRATION_aromaticity.md`.

## Result, recomputed from the committed table

Run `python scripts/recompute_primary_result.py` (needs pandas, numpy, scipy):

```
confirmed n=18, tolerated n=31
AUC = 0.708, one sided p = 0.0083, bootstrap 95% CI [0.547, 0.849]
```

Plain reading: pick one confirmed and one tolerated drug at random, and in about 71 percent of pairs the confirmed one has the higher number. The interval is wide because there are only 49 drugs.

## What has and has not been done

| Item | Status |
|---|---|
| Primary test above | Recomputed from `data/tox_eval_bench/confirmatory_features_v2.csv` |
| Full pipeline from PDB files | Code is in `scripts/`. **Not re-run when this README was written**, because it needs about 6 GB of PDB files that are not in the repo (`scripts/download_sabdab.py` fetches them) |
| Null and control analyses (flexibility model, SAP, B factors) | Scripts and result files exist; numbers are described in `PROJECT_MAP.md` and were not re-run here |
| Neural network trained in this project | None for the primary result. `experiments/` holds earlier exploratory work and checkpoints that are not part of it |
| Peer review or publication | None. |

## Known limits

* Small sample: 18 versus 31 drugs, and a confidence interval whose lower end is close to 0.5.
* Two confirmed drugs (golimumab, secukinumab) have missing loop residues in their crystal structures, listed in `PROJECT_MAP.md`.
* FAERS reports show association, not proof that a drug caused harm.
* `scripts/confirmatory_test.py` contains a hard coded path from another computer and will need editing to run.

## Where things are

| Path | What |
|---|---|
| `PROJECT_MAP.md` | plain language walkthrough of the pipeline |
| `PREREGISTRATION_aromaticity.md` | hypothesis and rules fixed in advance |
| `WALKTHROUGH.ipynb` | step by step notebook |
| `scripts/` | pipeline code |
| `data/tox_eval_bench/` | benchmark tables and results |
| `src/`, `experiments/` | earlier multi-agent and generative model work |

## License

No license has been chosen yet, so by default all rights are reserved.
