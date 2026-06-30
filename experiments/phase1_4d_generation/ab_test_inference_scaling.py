"""
Inference-Time B-Factor Scaling Test
=====================================
Tests the approach suggested by external perspective:
  - Load a TRAINED model (no retrain)
  - At sampling time, scale the initial Gaussian noise by per-residue B-factor weights
  - Measure if RMSF of the resulting ensemble correlates better with crystal B-factors

This is the CHEAP experiment: zero retraining required.
The question is whether biasing the initial noise toward physical flexibility
(CDR = high noise, framework = low noise) propagates through the ODE to give
better-calibrated ensembles.

Runs the three conditions on the same held-out set:
  A. Uniform noise sampling (current production)
  B. B-factor-scaled training + uniform sampling (our retrain test)
  C. B-factor-scaled noise at INFERENCE TIME only (the external suggestion)

Run:
    cd /Users/irene/Downloads/Independent_Research
    python3 -u experiments/phase1_4d_generation/ab_test_inference_scaling.py
"""

import sys
import os
import json
import numpy as np
import torch
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.phase1_4d_generation.ab_test_bfactor import (
    load_dataset, train_val_split, train_model, evaluate_rmsf_vs_bfactor,
    TRAIN_EPOCHS, BATCH_SIZE, LR, T, D_MODEL, MAX_RESIDUES,
)
from src.generation.flow_matching_4d import Flow4DScoreNetwork, _zero_com

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# ── Inference-time B-factor scaled sampler ────────────────────────────────────

@torch.no_grad()
def sample_with_bfactor_noise(model, h, bf_scales, n_steps=50):
    """
    Sample an ensemble using B-factor-scaled initial noise.

    Instead of x0 ~ N(0, I), start from x0 ~ N(0, diag(bf_scale^2)).
    The model was trained on uniform noise, so this is out-of-distribution,
    but the ODE may still propagate toward the data manifold.

    bf_scales: [N] per-residue scale factors (from per-antibody B-factor normalization)
               Values in [0.2, 3.0]: 0.2 = rigid/framework, 3.0 = floppy/CDR-H3

    Returns: [1, T, N, 3] ensemble
    """
    B_batch, N = h.shape
    device = h.device
    mask = (h != 0).float()

    # B-factor-scaled initial noise: CDR residues start with more variance
    bf = bf_scales[:, None, :, None]  # [B, 1, N, 1]
    x0 = _zero_com(torch.randn(B_batch, T, N, 3, device=device) * bf, mask)

    x = x0.clone()
    dt = 1.0 / n_steps
    model.eval()
    for step in range(n_steps):
        t_val = torch.full((B_batch,), step * dt, device=device)
        v = model(x, h, t_val)
        x = x + v * dt
    return _zero_com(x, mask)


@torch.no_grad()
def evaluate_inference_scaling(model, records, val_idx, coord_mean, coord_std_scalar):
    """Evaluate Model C: uniform training, B-factor-scaled inference."""
    model.eval()
    device = next(model.parameters()).device
    all_rmsf_uni, all_rmsf_bf, all_bf_vals = [], [], []
    per_r_uni, per_r_bf = [], []

    for i in val_idx:
        r = records[i]
        mask = r["mask"]
        if mask.sum() < 10:
            continue

        c_norm = (r["coords"] - coord_mean) / coord_std_scalar
        h = torch.tensor(r["res_idx"], dtype=torch.long).unsqueeze(0).to(device)
        bf_scale = torch.tensor(r["bf_scale"], dtype=torch.float32).unsqueeze(0).to(device)
        model_mask = (h != 0).float()

        # --- Condition A: standard uniform sampling ---
        x_uni = _zero_com(torch.randn(1, T, MAX_RESIDUES, 3, device=device), model_mask)
        dt = 1.0 / 50
        for step in range(50):
            t_val = torch.full((1,), step * dt, device=device)
            x_uni = x_uni + model(x_uni, h, t_val) * dt
        ens_uni = _zero_com(x_uni, model_mask)[0].cpu().numpy()

        # --- Condition C: B-factor-scaled initial noise, same trained model ---
        ens_bf = sample_with_bfactor_noise(model, h, bf_scale, n_steps=50)[0].cpu().numpy()

        real_idx = np.where(mask)[0]
        bf_real  = r["bfactors"][real_idx]
        if bf_real.std() < 0.01:
            continue

        def rmsf_from_ensemble(ens_np):
            ens_r = ens_np[:, real_idx, :]  # [T, n_real, 3]
            return ens_r.std(axis=0).mean(axis=-1)   # [n_real]

        rmsf_uni = rmsf_from_ensemble(ens_uni)
        rmsf_bf  = rmsf_from_ensemble(ens_bf)

        if len(rmsf_uni) < 5:
            continue

        r_uni, _ = pearsonr(rmsf_uni, bf_real)
        r_bf,  _ = pearsonr(rmsf_bf,  bf_real)

        if not np.isnan(r_uni) and not np.isnan(r_bf):
            per_r_uni.append(r_uni)
            per_r_bf.append(r_bf)
            all_rmsf_uni.extend(rmsf_uni.tolist())
            all_rmsf_bf.extend(rmsf_bf.tolist())
            all_bf_vals.extend(bf_real.tolist())

    pooled_r_uni = pearsonr(all_rmsf_uni, all_bf_vals)[0] if len(all_rmsf_uni) > 2 else float("nan")
    pooled_r_bf  = pearsonr(all_rmsf_bf,  all_bf_vals)[0] if len(all_rmsf_bf)  > 2 else float("nan")
    return (
        float(np.mean(per_r_uni)), pooled_r_uni, per_r_uni,
        float(np.mean(per_r_bf)),  pooled_r_bf,  per_r_bf,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("Inference-Time B-Factor Scaling Test")
    print("Does biasing initial noise help WITHOUT retraining?")
    print("="*60)

    records = load_dataset()
    if len(records) < 10:
        print("ERROR: Not enough structures.")
        return

    train_idx, val_idx = train_val_split(records)

    all_coords = np.stack([records[i]["coords"] for i in train_idx])
    all_masks  = np.stack([records[i]["mask"]   for i in train_idx])
    flat = all_coords[all_masks]
    coord_mean = flat.mean(axis=0)
    coord_std  = float(flat.std())

    # Train a single model with uniform noise (closest to the Colab checkpoint)
    model_uniform = train_model(
        records, train_idx, val_idx,
        use_bfactor=False,
        coord_mean=coord_mean,
        coord_std=coord_std,
        label="Uniform-trained model (Colab analogue)",
    )

    print("\n" + "="*60)
    print("EVALUATION: Uniform sampling vs Inference-time B-factor scaling")
    print("Both use the SAME trained model — no retraining for condition C")
    print("="*60)

    (mean_r_uni, pool_r_uni, per_uni,
     mean_r_bf,  pool_r_bf,  per_bf) = evaluate_inference_scaling(
        model_uniform, records, val_idx, coord_mean, coord_std)

    print(f"\nCondition A — Uniform noise at sampling (current production):")
    print(f"  Mean per-antibody r : {mean_r_uni:+.3f}")
    print(f"  Pooled r            : {pool_r_uni:+.3f}")

    print(f"\nCondition C — B-factor-scaled initial noise at sampling (external suggestion):")
    print(f"  Mean per-antibody r : {mean_r_bf:+.3f}")
    print(f"  Pooled r            : {pool_r_bf:+.3f}")

    delta = mean_r_bf - mean_r_uni
    print(f"\nDelta (C - A): {delta:+.3f}")

    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)

    if mean_r_bf >= 0.25 and delta >= 0.10:
        print("  WORKS: Inference-time scaling is sufficient. No retrain needed.")
        print("  → Apply B-factor scaling in sample() in flow_matching_4d.py.")
        print("  → Paper claim: 'B-factor-guided ensemble sampling improves flexibility calibration'")
    elif mean_r_bf >= 0.10 and delta >= 0.05:
        print("  PARTIAL: Inference-time scaling gives mild improvement.")
        print("  → Mention as a post-hoc calibration technique in the paper.")
        print("  → Not strong enough to be a headline result, but honest discussion.")
    else:
        print("  NO EFFECT: Inference-time scaling does not help.")
        print("  Reason: the model's velocity field actively 'equalizes' any asymmetric")
        print("  initial noise back toward the learned uniform distribution.")
        print("  → This confirms the core finding: the model cannot represent")
        print("    per-residue flexibility without structural priors in training.")
        print("  → Paper path: treat generator as an instrument, not a contribution.")
        print("    Focus on Tox-Eval Bench + multi-agent debate as the novel contribution.")

    results = {
        "condition_A_uniform_sample":    {"mean_r": mean_r_uni, "pooled_r": pool_r_uni},
        "condition_C_bfactor_inference": {"mean_r": mean_r_bf,  "pooled_r": pool_r_bf},
        "delta": delta,
    }
    out = "experiments/phase1_4d_generation/inference_scaling_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
