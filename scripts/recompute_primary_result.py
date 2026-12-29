"""Recompute the primary result from the committed results table.

Needs only pandas, numpy and scipy. Does not need the PDB files.
Test: one sided Mann-Whitney U, confirmed higher than tolerated (see PREREGISTRATION_aromaticity.md).
The bootstrap interval uses a fixed seed, so it can differ slightly from numbers
written elsewhere in this repository.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

CSV = Path(__file__).parent.parent / "data" / "tox_eval_bench" / "confirmatory_features_v2.csv"


def auc_and_p(a, b):
    u, p = mannwhitneyu(a, b, alternative="greater")
    return u / (len(a) * len(b)), p


def main():
    df = pd.read_csv(CSV)
    a = df[df.label == "confirmed"].exp_aromatic_frac.to_numpy()
    b = df[df.label == "tolerated"].exp_aromatic_frac.to_numpy()
    auc, p = auc_and_p(a, b)
    rng = np.random.default_rng(0)
    boots = [auc_and_p(rng.choice(a, len(a)), rng.choice(b, len(b)))[0] for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"confirmed n={len(a)}, tolerated n={len(b)}")
    print(f"AUC = {auc:.3f}, one sided p = {p:.4f}, bootstrap 95% CI [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
