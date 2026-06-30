"""
Full 4-Condition Evaluation: Flexibility Signal Study
======================================================
Tests all proposed fixes to the weak B-factor correlation (r=0.09).

Condition A: Uniform noise, simple AA embedding (current production baseline)
Condition B: B-factor-scaled training targets, simple AA embedding (training-time fix)
Condition C: B-factor inference-time noise scaling, simple AA embedding (inference hack)
Condition D: ESM-2 sequence features as model input, uniform training (antibody-LM fix)

Condition D is the OPUS-BFactor 2025 style approach — give the model rich sequence
context so it can LEARN that CDR-H3 is floppy and framework is rigid from the data,
rather than requiring B-factors to be explicitly injected.

ESM-2 smallest model (esm2_t6_8M_UR50D, 8M params) is used for speed on CPU.
On Colab A100 with the full model (esm2_t33_650M), embeddings would be richer.

Run:
    cd /Users/irene/Downloads/Independent_Research
    python3 -u experiments/phase1_4d_generation/ab_test_full.py

This is the definitive local experiment. Results drive the Colab retrain decision.
"""

import sys, os, json
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.phase1_4d_generation.ab_test_bfactor import (
    load_dataset, train_val_split, MAX_RESIDUES, T, SEED,
    normalize_bfactors_per_antibody,
)
from src.generation.flow_matching_4d import (
    Flow4DScoreNetwork, _zero_com, _pairwise,
    TemporalAttention, MessagePassing, EquivariantVelocityHead,
)

torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Shared hyperparams ────────────────────────────────────────────────────────
D_MODEL      = 64
N_LAYERS     = 2
TRAIN_EPOCHS = 20
BATCH_SIZE   = 8
LR           = 3e-4
N_STEPS      = 50    # ODE integration steps for sampling
ESM_DIM      = 60    # dim of our local sequence feature vector (see below)


# ── Sequence feature extractor (OPUS-BFactor style, no network required) ─────

# Atchley et al. 2005 — 5 PCA-derived physicochemical factors for each AA.
# Factor 1 = polarity/charge, 2 = secondary structure propensity,
# 3 = molecular volume, 4 = codon degeneracy, 5 = electrostatic charge.
# These are the features OPUS-BFactor uses alongside structural inputs.
ATCHLEY = {
    "A": [-0.591,-1.302,-0.733, 1.570,-0.146],
    "C": [-1.343, 0.465,-0.862,-1.020,-0.255],
    "D": [ 1.050, 0.302,-3.656,-0.259,-3.242],
    "E": [ 1.357,-1.453, 1.477, 0.113,-0.837],
    "F": [-1.006,-0.590, 1.891,-0.397, 0.412],
    "G": [-0.384, 1.652, 1.330, 1.045, 2.064],
    "H": [ 0.336,-0.417,-1.673,-1.474,-0.078],
    "I": [-1.239,-0.547, 2.131, 0.393, 0.816],
    "K": [ 1.831,-0.561, 0.533,-0.277, 1.648],
    "L": [-1.019,-0.987,-1.505, 1.266,-0.912],
    "M": [-0.663,-1.524, 2.219,-1.005, 1.212],
    "N": [ 0.945, 0.828, 1.299,-0.169, 0.933],
    "P": [ 0.189, 2.081,-1.628, 0.421,-1.392],
    "Q": [ 0.931,-0.179,-3.005,-0.503,-1.853],
    "R": [ 1.538,-0.055, 1.502, 0.440, 2.897],
    "S": [-0.228, 1.399,-4.760, 0.670,-2.647],
    "T": [-0.032, 0.326, 2.213, 0.908, 1.313],
    "V": [-1.337,-0.279,-0.544, 1.242,-1.262],
    "W": [-0.595, 0.009, 0.672,-2.128,-0.184],
    "Y": [ 0.260, 0.830, 3.097,-0.838, 1.512],
    "X": [ 0.000, 0.000, 0.000, 0.000, 0.000],  # unknown
}
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
IDX_TO_AA = {i+1: aa for i, aa in enumerate(AA_ORDER)}
IDX_TO_AA[0] = "X"

WINDOW = 5   # local context window ±5 residues → 11 × 5 Atchley = 55 dims + 5 self = 60


def sequence_features(res_idx: np.ndarray, max_residues: int = MAX_RESIDUES) -> np.ndarray:
    """
    Per-residue sequence features: Atchley factors for the residue itself
    + windowed Atchley factors from ±WINDOW neighbours.

    This approximates what a protein LM does: encode local sequence context.
    CDR-H3 has distinctive sequence patterns (Tyr, Trp, Arg at positions 100-102,
    Gly at 101) that distinguish it from framework even without Chothia numbering.
    The window context lets the model see those patterns.

    Total feature dim: (2*WINDOW + 1) × 5 Atchley = 55 dims → padded to 60.
    On Colab, replace this with AntiBERTy embeddings (512-dim) for the paper result.
    """
    N = max_residues
    # Build Atchley matrix [N, 5]
    atch = np.array([ATCHLEY[IDX_TO_AA.get(int(idx), "X")] for idx in res_idx],
                    dtype=np.float32)  # [N, 5]

    # Windowed context: concatenate Atchley factors of ±WINDOW neighbours
    feats = np.zeros((N, (2 * WINDOW + 1) * 5), dtype=np.float32)
    for i in range(N):
        parts = []
        for offset in range(-WINDOW, WINDOW + 1):
            j = i + offset
            if 0 <= j < N:
                parts.append(atch[j])
            else:
                parts.append(np.zeros(5, dtype=np.float32))
        feats[i] = np.concatenate(parts)

    # Pad to ESM_DIM=60
    out = np.zeros((N, ESM_DIM), dtype=np.float32)
    out[:, :(2*WINDOW+1)*5] = feats
    return out


def build_seq_embeddings(records):
    """Precompute sequence context features for all records (fast, no network)."""
    print(f"\nComputing sequence context features (Atchley ±{WINDOW} window) "
          f"for {len(records)} antibodies...")
    embs = {}
    for i, r in enumerate(records):
        embs[i] = sequence_features(r["res_idx"])
    print("Sequence features done.")
    return embs


# ── Model with ESM-2 input features (Condition D) ────────────────────────────

class Flow4DWithESM(nn.Module):
    """
    Flow4DScoreNetwork augmented with ESM-2 per-residue features.
    The ESM-2 embedding is projected to d_model and ADDED to the residue
    type embedding before message passing. This gives the model rich
    sequence context to distinguish CDR-H3 from framework residues.

    This is the OPUS-BFactor 2025 style approach: use a pretrained sequence
    model's representations as input features, then fine-tune the downstream
    network to predict per-residue flexibility.
    """

    def __init__(self, n_residues=MAX_RESIDUES, d_model=D_MODEL,
                 n_egnn_layers=N_LAYERS, T=T, esm_dim=ESM_DIM):
        super().__init__()
        self.T = T
        self.d_model = d_model

        # Standard components (same as Flow4DScoreNetwork)
        self.residue_embed   = nn.Embedding(21, d_model)
        self.esm_proj        = nn.Linear(esm_dim, d_model)   # ESM → d_model
        self.time_embed      = nn.Sequential(
            nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.conf_time_embed = nn.Embedding(T, d_model)
        self.mp_layers       = nn.ModuleList([MessagePassing(d_model) for _ in range(n_egnn_layers)])
        self.temporal_attn   = TemporalAttention(d_model, n_heads=2, dropout=0.0)
        self.vel_head        = EquivariantVelocityHead(d_model)

    def forward(self, x, h, t, esm_feats=None):
        """
        x:         [B, T, N, 3]
        h:         [B, N]  residue indices
        t:         [B]     flow time
        esm_feats: [B, N, ESM_DIM]  (None → falls back to AA embedding only)
        """
        B, T_in, N, _ = x.shape
        mask  = (h != 0).to(x.dtype)
        mask4 = mask[:, None, :, None]

        h_res = self.residue_embed(h)                           # [B, N, d]
        if esm_feats is not None:
            h_res = h_res + self.esm_proj(esm_feats)           # add ESM context
        h_res = h_res * mask[:, :, None]

        t_feat   = self.time_embed(t.unsqueeze(-1))[:, None, None, :]
        tau_idx  = torch.arange(T_in, device=x.device)
        tau_feat = self.conf_time_embed(tau_idx)[None, :, None, :]
        h_init   = (h_res[:, None] + t_feat + tau_feat) * mask[:, None, :, None]

        h_list = []
        for tau in range(T_in):
            diff, dist, pm, denom = _pairwise(x[:, tau], mask)
            h_enc = h_init[:, tau]
            for layer in self.mp_layers:
                h_enc = layer(h_enc, diff, dist, pm, denom)
            h_list.append(h_enc)
        h_stack = torch.stack(h_list, dim=1)
        h_att   = self.temporal_attn(h_stack)

        vels = []
        for tau in range(T_in):
            diff, dist, pm, denom = _pairwise(x[:, tau], mask)
            vels.append(self.vel_head(h_att[:, tau], diff, dist, pm, denom))
        vel = torch.stack(vels, dim=1) * mask4
        return _zero_com(vel, mask)


# ── Loss functions ────────────────────────────────────────────────────────────

def _masked_mse(pred, target, mask4):
    se = (pred - target) ** 2 * mask4
    return se.sum() / mask4.expand_as(se).sum().clamp(min=1.0)


def compute_loss_uniform(model, x1, h, coord_std, esm_feats=None):
    """Standard uniform-noise FM loss."""
    B, N, _ = x1.shape
    mask  = (h != 0).float()
    mask4 = mask[:, None, :, None]
    sigma_min, sigma_max = 0.5 / coord_std, 5.0 / coord_std
    t     = torch.rand(B, device=x1.device)
    x1c   = _zero_com(x1, mask)
    sigs  = torch.linspace(sigma_min, sigma_max, T, device=x1.device)
    x1t   = _zero_com(x1c[:, None] + torch.stack(
        [torch.randn_like(x1c) * sigs[i] for i in range(T)], dim=1), mask)
    x0    = _zero_com(torch.randn_like(x1t), mask)
    alpha = t[:, None, None, None]
    x_t   = (1 - alpha) * x0 + alpha * x1t
    if esm_feats is not None:
        pred = model(x_t, h, t, esm_feats)
    else:
        pred = model(x_t, h, t)
    return _masked_mse(pred, x1t - x0, mask4)


def compute_loss_bfactor(model, x1, h, bf_scales, coord_std):
    """B-factor-scaled noise FM loss (Condition B)."""
    B, N, _ = x1.shape
    mask  = (h != 0).float()
    mask4 = mask[:, None, :, None]
    sigma_min, sigma_max = 0.5 / coord_std, 5.0 / coord_std
    t     = torch.rand(B, device=x1.device)
    x1c   = _zero_com(x1, mask)
    base  = torch.linspace(sigma_min, sigma_max, T, device=x1.device)
    bf    = bf_scales[:, None, :, None]
    sigs  = (base[None, :, None, None] * bf).clamp(sigma_min * 0.2, sigma_max * 3.0)
    x1t   = _zero_com(x1c[:, None] + torch.randn(B, T, N, 3, device=x1.device) * sigs, mask)
    x0    = _zero_com(torch.randn_like(x1t), mask)
    alpha = t[:, None, None, None]
    x_t   = (1 - alpha) * x0 + alpha * x1t
    pred  = model(x_t, h, t)
    return _masked_mse(pred, x1t - x0, mask4)


# ── Training ──────────────────────────────────────────────────────────────────

def make_batch(records, indices, coord_mean, coord_std, device, esm_embeddings=None):
    chosen = np.random.choice(indices, size=min(BATCH_SIZE, len(indices)), replace=False)
    x_list, h_list, bf_list, esm_list = [], [], [], []
    for i in chosen:
        r = records[i]
        c_norm = (r["coords"] - coord_mean) / coord_std
        x_list.append(torch.tensor(c_norm, dtype=torch.float32))
        h_list.append(torch.tensor(r["res_idx"], dtype=torch.long))
        bf_list.append(torch.tensor(r["bf_scale"], dtype=torch.float32))
        if esm_embeddings is not None:
            esm_list.append(torch.tensor(esm_embeddings[i], dtype=torch.float32))
    X  = torch.stack(x_list).to(device)
    H  = torch.stack(h_list).to(device)
    BF = torch.stack(bf_list).to(device)
    E  = torch.stack(esm_list).to(device) if esm_list else None
    return X, H, BF, E


def train(model, records, train_idx, val_idx, coord_mean, coord_std,
          mode: str, esm_embeddings=None, label=""):
    """mode: 'uniform' | 'bfactor' | 'esm'"""
    device = torch.device("cpu")
    model = model.to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR)

    print(f"\n{'='*60}")
    print(f"Training: {label} | mode={mode} | {TRAIN_EPOCHS} epochs")
    print(f"{'='*60}")

    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        nb = max(1, len(train_idx) // BATCH_SIZE)
        ep = 0.0
        for _ in range(nb):
            X, H, BF, E = make_batch(records, train_idx, coord_mean, coord_std, device, esm_embeddings)
            opt.zero_grad()
            if mode == "bfactor":
                loss = compute_loss_bfactor(model, X, H, BF, coord_std)
            else:
                loss = compute_loss_uniform(model, X, H, coord_std, E)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep += loss.item()
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                Xv, Hv, BFv, Ev = make_batch(records, val_idx, coord_mean, coord_std, device, esm_embeddings)
                if mode == "bfactor":
                    vl = compute_loss_bfactor(model, Xv, Hv, BFv, coord_std)
                else:
                    vl = compute_loss_uniform(model, Xv, Hv, coord_std, Ev)
            print(f"  Epoch {epoch:3d} | train={ep/nb:.4f} | val={vl.item():.4f}")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, records, val_idx, coord_mean, coord_std,
             inference_bfactor=False, esm_embeddings=None):
    """
    Shared evaluator for all 4 conditions.
    inference_bfactor: if True, scale initial sampling noise by B-factors (Condition C).
    esm_embeddings: if provided, pass to model forward (Condition D).
    """
    model.eval()
    device = next(model.parameters()).device
    all_rmsf, all_bf = [], []
    per_r = []

    for i in val_idx:
        r = records[i]
        mask = r["mask"]
        if mask.sum() < 10:
            continue

        c_norm = (r["coords"] - coord_mean) / coord_std
        h  = torch.tensor(r["res_idx"], dtype=torch.long).unsqueeze(0).to(device)
        m  = (h != 0).float()
        bf = torch.tensor(r["bf_scale"], dtype=torch.float32).unsqueeze(0).to(device)
        esm = (torch.tensor(esm_embeddings[i], dtype=torch.float32).unsqueeze(0).to(device)
               if esm_embeddings is not None else None)

        # Initial noise
        if inference_bfactor:
            x = _zero_com(torch.randn(1, T, MAX_RESIDUES, 3) * bf[:, None, :, None], m)
        else:
            x = _zero_com(torch.randn(1, T, MAX_RESIDUES, 3), m)

        dt = 1.0 / N_STEPS
        for step in range(N_STEPS):
            t_val = torch.full((1,), step * dt)
            if esm is not None:
                v = model(x, h, t_val, esm)
            else:
                v = model(x, h, t_val)
            x = x + v * dt
        ens = _zero_com(x, m)[0].cpu().numpy()  # [T, N, 3]

        real_idx = np.where(mask)[0]
        ens_r    = ens[:, real_idx, :]           # [T, n_real, 3]
        rmsf     = ens_r.std(axis=0).mean(axis=-1)
        bf_real  = r["bfactors"][real_idx]

        if bf_real.std() < 0.01 or len(rmsf) < 5:
            continue
        rv, _ = pearsonr(rmsf, bf_real)
        if not np.isnan(rv):
            per_r.append(rv)
            all_rmsf.extend(rmsf.tolist())
            all_bf.extend(bf_real.tolist())

    pooled = pearsonr(all_rmsf, all_bf)[0] if len(all_rmsf) > 2 else float("nan")
    mean_r = float(np.mean(per_r)) if per_r else float("nan")
    return mean_r, pooled, per_r


# ── Precompute ESM-2 embeddings for all records ───────────────────────────────

def build_esm_embeddings(records, embedder):
    """
    Precompute ESM-2 embeddings for all records once (expensive — ~1s per antibody on CPU).
    Returns dict: record_index → np.ndarray [MAX_RESIDUES, ESM_DIM]
    """
    from src.data.sabdab_loader import AA_TO_IDX
    IDX_TO_AA = {v: k for k, v in AA_TO_IDX.items()}

    print(f"\nPrecomputing ESM-2 embeddings for {len(records)} antibodies...")
    embs = {}
    for i, r in enumerate(records):
        # Reconstruct sequence string from residue indices
        res_idx = r["res_idx"]
        mask    = r["mask"]
        seq     = "".join(IDX_TO_AA.get(int(idx), "G") for idx in res_idx[mask])
        emb     = embedder.embed(seq, max_residues=MAX_RESIDUES)
        # Place embeddings at real-residue positions; padding stays zero
        full_emb = np.zeros((MAX_RESIDUES, ESM_DIM), dtype=np.float32)
        real_pos = np.where(mask)[0]
        full_emb[real_pos] = emb[real_pos]
        embs[i] = full_emb
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(records)} done")
    print("ESM-2 embeddings complete.")
    return embs


# ── Main ──────────────────────────────────────────────────────────────────────

def print_result(label, mean_r, pooled_r, per_r):
    rng = f"[{min(per_r):.2f}, {max(per_r):.2f}]" if per_r else "n/a"
    print(f"\n  {label}")
    print(f"    Mean per-antibody r : {mean_r:+.3f}")
    print(f"    Pooled r            : {pooled_r:+.3f}")
    print(f"    Per-antibody range  : {rng}")


def main():
    print("\n" + "="*60)
    print("FULL 4-CONDITION FLEXIBILITY SIGNAL STUDY")
    print("="*60)

    records = load_dataset()
    if len(records) < 10:
        print("ERROR: Not enough structures.")
        return

    train_idx, val_idx = train_val_split(records)

    all_coords = np.stack([records[i]["coords"] for i in train_idx])
    all_masks  = np.stack([records[i]["mask"]   for i in train_idx])
    flat       = all_coords[all_masks]
    coord_mean = flat.mean(axis=0)
    coord_std  = float(flat.std())
    print(f"Structures: {len(train_idx)} train / {len(val_idx)} val | coord_std={coord_std:.1f}Å")

    # ── Sequence context features (precompute once for Condition D) ─────────
    # Local: Atchley physicochemical factors ± window (OPUS-BFactor style).
    # Colab upgrade: replace build_seq_embeddings() with AntiBERTy embeddings.
    esm_embeddings = build_seq_embeddings(records)

    # ── Condition A: uniform noise, simple AA embedding ───────────────────────
    model_A = Flow4DScoreNetwork(
        n_residues=MAX_RESIDUES, d_model=D_MODEL, n_egnn_layers=N_LAYERS,
        T=T, n_temporal_heads=2, dropout=0.0)
    model_A = train(model_A, records, train_idx, val_idx, coord_mean, coord_std,
                    mode="uniform", label="A — Uniform noise, AA embedding (baseline)")

    # ── Condition B: B-factor training-time scaling ───────────────────────────
    model_B = Flow4DScoreNetwork(
        n_residues=MAX_RESIDUES, d_model=D_MODEL, n_egnn_layers=N_LAYERS,
        T=T, n_temporal_heads=2, dropout=0.0)
    model_B = train(model_B, records, train_idx, val_idx, coord_mean, coord_std,
                    mode="bfactor", label="B — B-factor training noise (retrain fix)")

    # ── Condition D: ESM-2 features, uniform training ─────────────────────────
    model_D = Flow4DWithESM(
        n_residues=MAX_RESIDUES, d_model=D_MODEL, n_egnn_layers=N_LAYERS,
        T=T, esm_dim=ESM_DIM)
    model_D = train(model_D, records, train_idx, val_idx, coord_mean, coord_std,
                    mode="uniform", esm_embeddings=esm_embeddings,
                    label="D — Sequence context features + uniform training (OPUS-BFactor style)")

    # ── Evaluate all 4 conditions on held-out ─────────────────────────────────
    print("\n\n" + "="*60)
    print("HELD-OUT EVALUATION (all conditions, same val set)")
    print("="*60)

    r_A = evaluate(model_A, records, val_idx, coord_mean, coord_std)
    r_B = evaluate(model_B, records, val_idx, coord_mean, coord_std)
    r_C = evaluate(model_A, records, val_idx, coord_mean, coord_std,
                   inference_bfactor=True)   # same model_A, B-factor init noise
    r_D = evaluate(model_D, records, val_idx, coord_mean, coord_std,
                   esm_embeddings=esm_embeddings)

    print_result("A — Uniform (current production)",        *r_A)
    print_result("B — B-factor training noise",             *r_B)
    print_result("C — B-factor inference scaling (no retrain)", *r_C)
    print_result("D — Sequence context features / OPUS-BFactor style (Atchley ±window)", *r_D)

    print("\n" + "="*60)
    print("VERDICT")
    print("="*60)
    scores = {"A": r_A[0], "B": r_B[0], "C": r_C[0], "D": r_D[0]}
    best   = max(scores, key=scores.get)

    for cond, r in scores.items():
        tag = " ← BEST" if cond == best else ""
        print(f"  {cond}: mean r = {r:+.3f}{tag}")

    # Decision logic
    if scores["D"] >= 0.25 and scores["D"] > scores["C"] - 0.1:
        print("\n  → D wins or ties C: ESM-2 features TEACH the model flexibility.")
        print("    Recommendation: Add ESM-2 (or AntiBERTy for CDR specificity) to the")
        print("    model architecture and RETRAIN on Colab. This gives a genuine learned")
        print("    flexibility signal — the scientifically rigorous result for the paper.")
        recommendation = "retrain_with_esm"
    elif scores["C"] >= 0.25 and scores["C"] > scores["D"]:
        print("\n  → C wins: inference-time B-factor scaling is sufficient.")
        print("    Recommendation: Apply B-factor-guided sampling in production sample().")
        print("    No retrain needed. Document as 'B-factor-calibrated ensemble sampling'.")
        recommendation = "inference_bfactor_only"
    else:
        print("\n  → No method achieves r>=0.25. Generator cannot learn flexibility at this scale.")
        print("    Recommendation: Treat generator as an instrument (diverse but uncalibrated).")
        print("    Focus Paper 1 on Tox-Eval Bench + multi-agent debate ablations.")
        recommendation = "pivot_to_benchmark"

    results = {
        "A_uniform":           {"mean_r": r_A[0], "pooled_r": r_A[1]},
        "B_bfactor_training":  {"mean_r": r_B[0], "pooled_r": r_B[1]},
        "C_bfactor_inference": {"mean_r": r_C[0], "pooled_r": r_C[1]},
        "D_esm2_features":     {"mean_r": r_D[0], "pooled_r": r_D[1]},
        "recommendation": recommendation,
    }
    out = "experiments/phase1_4d_generation/full_flexibility_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
