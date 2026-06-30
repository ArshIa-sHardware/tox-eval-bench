"""
Local A/B Test: Uniform Noise vs Per-Antibody B-factor-Scaled Noise
====================================================================
Tests whether training with B-factor-scaled noise teaches the model to
generate structurally realistic per-residue flexibility (floppy CDRs,
rigid framework), measured by Pearson r against crystal B-factors on
HELD-OUT antibodies (no data leakage — held-out PDBs never seen in train).

Run:
    cd /Users/irene/Downloads/Independent_Research
    python3 -u experiments/phase1_4d_generation/ab_test_bfactor.py

Expected runtime: 5-10 min on CPU with ~40 local structures.
"""

import sys
import os
import json
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import biotite.structure.io.pdb as pdb_io
import biotite.structure as struc

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR       = "data/sabdab"
PDB_DIR        = "data/sabdab/pdb_files"
SUMMARY_PATH   = "data/sabdab/sabdab_summary_all.tsv"
MAX_STRUCTURES = 60   # use first 60 cached PDBs (fast local run)
MAX_RESIDUES   = 150
TRAIN_EPOCHS   = 20   # enough to show signal direction without overfitting
BATCH_SIZE     = 8
LR             = 3e-4
T              = 8    # conformations per ensemble
D_MODEL        = 64   # smaller than production (128) — fast local test
N_LAYERS       = 2    # vs 4 in production
VAL_FRAC       = 0.25 # 25% held-out (more than usual so we have signal)
SEED           = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Import project modules ────────────────────────────────────────────────────
from src.data.sabdab_loader import (
    filter_sabdab_entries,
    THREE_TO_ONE, AA_TO_IDX,
)
from src.generation.flow_matching_4d import (
    Flow4DScoreNetwork, _zero_com, _pairwise,
)

# ── B-factor parser (extends the existing loader) ────────────────────────────

def parse_antibody_ca_with_bfactors(filepath, hchain, lchain, max_residues=150):
    """
    Parse Cα coordinates, residue indices, AND B-factors from a PDB file.

    B-factors live in columns 60-66 of every ATOM record (PDB format spec).
    Biotite's get_structure() doesn't expose them as annotations in all versions,
    so we parse them directly from the raw ATOM lines in a first pass, keyed by
    (chain_id, res_id, ins_code), then match to the Cα atoms we extract via biotite.

    Returns (coords [N,3], res_idx [N], bfactors [N]) or None on failure.
    """
    try:
        # --- Pass 1: read B-factors directly from raw ATOM lines ---
        # Key: (chain_id, res_seq_num, ins_code) → B-factor of CA atom
        bf_map = {}
        with open(filepath) as f:
            for line in f:
                if not line.startswith("ATOM"):
                    continue
                atom_name = line[12:16].strip()
                if atom_name != "CA":
                    continue
                chain   = line[21].strip()
                res_seq = line[22:26].strip()
                ins     = line[26].strip()
                try:
                    bf = float(line[60:66])
                except (ValueError, IndexError):
                    bf = 0.0
                bf_map[(chain, res_seq, ins)] = bf

        # --- Pass 2: extract Cα coords + residue types via biotite ---
        pdb_file  = pdb_io.PDBFile.read(filepath)
        structure = pdb_io.get_structure(pdb_file, model=1)
        aa_mask   = struc.filter_amino_acids(structure)
        ca_mask   = structure.atom_name == "CA"
        ca_atoms  = structure[aa_mask & ca_mask]

        coords_list, res_idx_list, bfactor_list = [], [], []

        for chain_id in [hchain, lchain]:
            for chain_try in [chain_id, chain_id.upper(), chain_id.lower()]:
                chain_atoms = ca_atoms[ca_atoms.chain_id == chain_try]
                if len(chain_atoms) == 0:
                    continue
                coords_list.append(chain_atoms.coord.astype(np.float32))
                for res_name in chain_atoms.res_name:
                    one = THREE_TO_ONE.get(res_name, "X")
                    res_idx_list.append(AA_TO_IDX.get(one, 0))
                # Look up B-factors from our raw-parse map
                for atom in chain_atoms:
                    key = (str(chain_try), str(atom.res_id), str(atom.ins_code).strip())
                    bfactor_list.append(bf_map.get(key, 0.0))
                break  # found this chain, move to next

        if not coords_list:
            return None

        coords   = np.concatenate(coords_list, axis=0)
        res_idx  = np.array(res_idx_list, dtype=np.int64)
        bfactors = np.array(bfactor_list,  dtype=np.float32)

        n = len(coords)
        if n == 0:
            return None
        if n > max_residues:
            coords, res_idx, bfactors = (
                coords[:max_residues], res_idx[:max_residues], bfactors[:max_residues])
            n = max_residues
        if n < max_residues:
            pad = max_residues - n
            coords   = np.vstack([coords,   np.zeros((pad, 3), dtype=np.float32)])
            res_idx  = np.concatenate([res_idx,  np.zeros(pad, dtype=np.int64)])
            bfactors = np.concatenate([bfactors, np.zeros(pad, dtype=np.float32)])

        return coords, res_idx, bfactors

    except Exception:
        return None


def normalize_bfactors_per_antibody(bfactors, mask):
    """
    Per-antibody B-factor normalization.
    Key design choice: normalize per-antibody (not globally) so that crystal
    packing effects and resolution differences don't dominate. A high B-factor
    in one crystal means floppy RELATIVE TO THAT STRUCTURE — which is what we want.
    Returns scale factors in [0.2, 3.0] for each residue.
    """
    real = bfactors[mask]
    if len(real) == 0 or real.std() < 1e-6:
        return np.ones_like(bfactors)

    # Z-score within this antibody
    z = (bfactors - real.mean()) / (real.std() + 1e-6)
    # Shift to positive: exp-like scale centered at 1.0
    scale = np.exp(0.5 * z)
    # Clamp: rigid residues get min 0.2x noise, floppy get max 3.0x
    scale = np.clip(scale, 0.2, 3.0)
    scale[~mask] = 0.0  # zero out padding
    return scale.astype(np.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_dataset():
    """Load local PDB files with B-factors. No downloading."""
    import csv
    entries = []
    with open(SUMMARY_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                res = float(row.get("resolution", "99"))
            except ValueError:
                continue
            if res > 3.0:
                continue
            if not row.get("Hchain") or not row.get("Lchain"):
                continue
            pdb_path = os.path.join(PDB_DIR, f"{row['pdb'].lower()}.pdb")
            if os.path.exists(pdb_path):
                entries.append({
                    "pdb": row["pdb"],
                    "Hchain": row["Hchain"],
                    "Lchain": row["Lchain"],
                    "path": pdb_path,
                })
            if len(entries) >= MAX_STRUCTURES:
                break

    print(f"Found {len(entries)} locally cached PDB files to use.")

    records = []
    for e in entries:
        result = parse_antibody_ca_with_bfactors(e["path"], e["Hchain"], e["Lchain"], MAX_RESIDUES)
        if result is None:
            continue
        coords, res_idx, bfactors = result
        mask = res_idx != 0
        if mask.sum() < 10:
            continue
        records.append({
            "pdb": e["pdb"],
            "coords": coords,
            "res_idx": res_idx,
            "bfactors": bfactors,
            "mask": mask,
            "bf_scale": normalize_bfactors_per_antibody(bfactors, mask),
        })

    print(f"Successfully parsed: {len(records)} structures with B-factors")
    return records


def train_val_split(records):
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(records))
    n_val = max(4, int(len(records) * VAL_FRAC))
    val_idx   = idx[:n_val].tolist()
    train_idx = idx[n_val:].tolist()
    print(f"Split: {len(train_idx)} train / {len(val_idx)} val (held-out by PDB)")
    return train_idx, val_idx


# ── Mini flow matcher with switchable noise mode ───────────────────────────────

def compute_loss(model, x1_batch, h_batch, bf_scales_batch, use_bfactor: bool, coord_std: float):
    """
    FM loss with either uniform or B-factor-scaled per-residue noise.

    UNIFORM mode: all residues get sigma drawn from linspace(0.5, 5.0 Å)
    BFACTOR mode: each residue's sigma = base_sigma * bf_scale[residue]
                  where bf_scale is normalized per-antibody B-factor
    """
    device = x1_batch.device
    B, N, _ = x1_batch.shape
    mask     = (h_batch != 0).float()
    mask4    = mask[:, None, :, None]

    sigma_min = 0.5  / coord_std
    sigma_max = 5.0  / coord_std

    t = torch.rand(B, device=device)
    x1 = _zero_com(x1_batch, mask)

    if use_bfactor and bf_scales_batch is not None:
        # Per-residue, per-conformation sigma — this is the key fix
        # bf_scales: [B, N], expanded to [B, T, N, 1]
        base_sigmas = torch.linspace(sigma_min, sigma_max, T, device=device)  # [T]
        bf = bf_scales_batch[:, None, :, None]    # [B, 1, N, 1]
        slot_sigmas = base_sigmas[None, :, None, None]  # [1, T, 1, 1]
        sigmas_full = (slot_sigmas * bf).clamp(sigma_min * 0.2, sigma_max * 3.0)  # [B,T,N,1]
        noise = torch.randn(B, T, N, 3, device=device) * sigmas_full
    else:
        # Uniform: same sigma schedule for every residue (current production code)
        sigmas = torch.linspace(sigma_min, sigma_max, T, device=device)
        noise = torch.stack([torch.randn_like(x1) * sigmas[tau] for tau in range(T)], dim=1)

    x1_traj = _zero_com(x1[:, None] + noise, mask)
    x0      = _zero_com(torch.randn(B, T, N, 3, device=device), mask)
    alpha   = t[:, None, None, None]
    x_t     = (1 - alpha) * x0 + alpha * x1_traj
    target  = x1_traj - x0

    pred = model(x_t, h_batch, t)
    se   = (pred - target) ** 2 * mask4
    loss = se.sum() / mask4.sum().clamp(min=1.0)
    return loss


def make_batch(records, indices, device, coord_mean, coord_std_scalar):
    chosen = np.random.choice(indices, size=min(BATCH_SIZE, len(indices)), replace=False)
    coords_list, res_list, bf_list = [], [], []
    for i in chosen:
        r = records[i]
        c_norm = (r["coords"] - coord_mean) / coord_std_scalar
        coords_list.append(torch.tensor(c_norm, dtype=torch.float32))
        res_list.append(torch.tensor(r["res_idx"], dtype=torch.long))
        bf_list.append(torch.tensor(r["bf_scale"], dtype=torch.float32))
    return (
        torch.stack(coords_list).to(device),
        torch.stack(res_list).to(device),
        torch.stack(bf_list).to(device),
    )


def train_model(records, train_idx, val_idx, use_bfactor: bool, coord_mean, coord_std, label: str):
    device = torch.device("cpu")

    model = Flow4DScoreNetwork(
        n_residues=MAX_RESIDUES,
        d_model=D_MODEL,
        n_egnn_layers=N_LAYERS,
        T=T,
        n_temporal_heads=2,
        dropout=0.0,
        grad_checkpoint=False,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    coord_std_scalar = float(coord_std)

    print(f"\n{'='*55}")
    print(f"Training: {label} | use_bfactor={use_bfactor} | {TRAIN_EPOCHS} epochs")
    print(f"{'='*55}")

    best_val = float("inf")
    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        n_batches = max(1, len(train_idx) // BATCH_SIZE)
        ep_loss = 0.0
        for _ in range(n_batches):
            x1, h, bf = make_batch(records, train_idx, device, coord_mean, coord_std_scalar)
            optimizer.zero_grad()
            loss = compute_loss(model, x1, h, bf, use_bfactor, coord_std_scalar)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()

        avg = ep_loss / n_batches
        if epoch % 5 == 0 or epoch == 1:
            # Quick val loss
            model.eval()
            with torch.no_grad():
                xv, hv, bfv = make_batch(records, val_idx, device, coord_mean, coord_std_scalar)
                vl = compute_loss(model, xv, hv, bfv, use_bfactor, coord_std_scalar)
            print(f"  Epoch {epoch:3d} | train={avg:.4f} | val={vl.item():.4f}")
            if vl.item() < best_val:
                best_val = vl.item()

    return model


# ── Evaluation: held-out RMSF vs crystal B-factors ───────────────────────────

@torch.no_grad()
def evaluate_rmsf_vs_bfactor(model, records, val_idx, coord_mean, coord_std_scalar):
    """
    For each held-out antibody:
    1. Sample an ensemble (T conformations) from the model
    2. Compute per-residue RMSF of the ensemble (how much each residue wiggles)
    3. Correlate with crystal B-factors (ground truth flexibility)

    This is the REAL metric: does the model LEARN that CDR-H3 is floppy and
    framework is rigid? B-factors are only used as validation labels here —
    they were NOT seen during training for the uniform model.
    """
    model.eval()
    device = next(model.parameters()).device
    all_rmsf, all_bf = [], []
    per_ab_r = []

    for i in val_idx:
        r = records[i]
        mask = r["mask"]
        if mask.sum() < 10:
            continue

        c_norm = (r["coords"] - coord_mean) / coord_std_scalar
        h = torch.tensor(r["res_idx"], dtype=torch.long).unsqueeze(0).to(device)

        # Sample ensemble: T conformations
        x = _zero_com(torch.randn(1, T, MAX_RESIDUES, 3, device=device),
                      (h != 0).float())
        dt = 1.0 / 50
        model_mask = (h != 0).float()
        for step in range(50):
            t_val = torch.full((1,), step * dt, device=device)
            v = model(x, h, t_val)
            x = x + v * dt
        ensemble = _zero_com(x, model_mask)  # [1, T, N, 3]

        # Denormalize to Angstrom space
        ens_np = ensemble[0].cpu().numpy()  # [T, N, 3]
        ens_ang = ens_np * coord_std_scalar  # simplified denorm for relative comparison

        # Per-residue RMSF: std of each residue's position across ensemble
        real_res = np.where(mask)[0]
        ens_real = ens_ang[:, real_res, :]  # [T, n_real, 3]
        rmsf = ens_real.std(axis=0).mean(axis=-1)  # [n_real]

        # Crystal B-factors for real residues
        bf_real = r["bfactors"][real_res]

        if len(rmsf) < 5 or bf_real.std() < 0.01:
            continue

        r_val, _ = pearsonr(rmsf, bf_real)
        if not np.isnan(r_val):
            per_ab_r.append(r_val)
            all_rmsf.extend(rmsf.tolist())
            all_bf.extend(bf_real.tolist())

    pooled_r = pearsonr(all_rmsf, all_bf)[0] if len(all_rmsf) > 2 else float("nan")
    mean_r   = float(np.mean(per_ab_r)) if per_ab_r else float("nan")
    return mean_r, pooled_r, per_ab_r


# ── Construction check ────────────────────────────────────────────────────────

def construction_check(records, train_idx, coord_mean, coord_std_scalar):
    """
    Sanity check: does the B-factor-scaled training TARGET have the right correlation?
    If this is < 0.9, the B-factor injection itself is broken.
    If this is ~0.97 (as measured previously), the targets are correct.
    """
    rmsf_list, bf_list = [], []
    for i in train_idx[:20]:  # check first 20 train structures
        r = records[i]
        mask = r["mask"]
        if mask.sum() < 5:
            continue

        sigma_min = 0.5 / coord_std_scalar
        sigma_max = 5.0 / coord_std_scalar

        c_norm = (r["coords"] - coord_mean) / coord_std_scalar
        x1 = torch.tensor(c_norm, dtype=torch.float32).unsqueeze(0)
        bf = torch.tensor(r["bf_scale"], dtype=torch.float32).unsqueeze(0)

        base_sigmas = torch.linspace(sigma_min, sigma_max, T)
        bf_full = bf[:, None, :, None]
        slot_sigmas = base_sigmas[None, :, None, None]
        sigmas_full = (slot_sigmas * bf_full).clamp(sigma_min * 0.2, sigma_max * 3.0)

        noise = torch.randn(1, T, MAX_RESIDUES, 3) * sigmas_full
        targets = x1[:, None] + noise  # [1, T, N, 3]

        real = mask
        real_idx = np.where(real)[0]
        t_np = targets[0].numpy()[:, real_idx, :]  # [T, n_real, 3]
        rmsf = t_np.std(axis=0).mean(axis=-1)

        bf_real = r["bfactors"][real_idx]
        if bf_real.std() > 0.01 and len(rmsf) > 5:
            rmsf_list.extend(rmsf.tolist())
            bf_list.extend(bf_real.tolist())

    if len(rmsf_list) < 10:
        return float("nan")
    return pearsonr(rmsf_list, bf_list)[0]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*55)
    print("B-Factor A/B Test — Local Validation")
    print("="*55)

    records = load_dataset()
    if len(records) < 10:
        print("ERROR: Not enough structures. Check data/sabdab/pdb_files/")
        return

    train_idx, val_idx = train_val_split(records)

    # Compute normalization from train set only (no leakage)
    all_coords = np.stack([records[i]["coords"] for i in train_idx])
    all_masks  = np.stack([records[i]["mask"]   for i in train_idx])
    flat = all_coords[all_masks]
    coord_mean = flat.mean(axis=0)
    coord_std  = float(flat.std())  # scalar for simplicity
    print(f"Coord std (train only): {coord_std:.2f} Å")

    # Construction check: verify B-factor targets are correct
    cc = construction_check(records, train_idx, coord_mean, coord_std)
    print(f"\nCONSTRUCTION CHECK (target RMSF vs B-factor r): {cc:.3f}")
    print(f"  {'PASS (>=0.90)' if cc >= 0.90 else 'FAIL — B-factor injection broken'}")

    # Train Model A: uniform noise (current production setup)
    model_uniform = train_model(records, train_idx, val_idx, False, coord_mean, coord_std,
                                 label="Model A — Uniform Noise (current)")

    # Train Model B: per-antibody B-factor-scaled noise (the patch)
    model_bfactor = train_model(records, train_idx, val_idx, True, coord_mean, coord_std,
                                 label="Model B — B-factor Scaled Noise (patch)")

    # Evaluate both on held-out
    print("\n" + "="*55)
    print("HELD-OUT EVALUATION: Model RMSF vs Crystal B-factors")
    print("="*55)

    mean_r_u, pool_r_u, per_u = evaluate_rmsf_vs_bfactor(
        model_uniform, records, val_idx, coord_mean, coord_std)
    mean_r_b, pool_r_b, per_b = evaluate_rmsf_vs_bfactor(
        model_bfactor, records, val_idx, coord_mean, coord_std)

    print(f"\nModel A — Uniform Noise:")
    print(f"  Mean per-antibody r : {mean_r_u:+.3f}")
    print(f"  Pooled r            : {pool_r_u:+.3f}")
    print(f"  Per-antibody range  : [{min(per_u):.2f}, {max(per_u):.2f}]" if per_u else "  (no valid antibodies)")

    print(f"\nModel B — B-factor Scaled Noise:")
    print(f"  Mean per-antibody r : {mean_r_b:+.3f}")
    print(f"  Pooled r            : {pool_r_b:+.3f}")
    print(f"  Per-antibody range  : [{min(per_b):.2f}, {max(per_b):.2f}]" if per_b else "  (no valid antibodies)")

    delta = mean_r_b - mean_r_u
    print(f"\nDELTA (B-factor - Uniform): {delta:+.3f}")

    print("\n" + "="*55)
    print("VERDICT")
    print("="*55)
    if mean_r_b >= 0.25 and delta >= 0.10:
        verdict = "PASS — B-factor patch works. Proceed to Colab retrain."
        action  = "Patch the training noise in flow_matching_4d.py, update loader to save B-factors, retrain on Colab."
    elif mean_r_b >= 0.10 and delta >= 0.05:
        verdict = "PARTIAL — Signal improved but weak. Add antibody-LM features (AntiBERTy) as Step 2."
        action  = "Patch B-factor noise + plan AntiBERTy CDR embedding as next ablation."
    else:
        verdict = "FAIL — Small model can't generalize B-factor signal. Move to benchmark pillars as primary contribution."
        action  = "De-emphasize generator signal. Strengthen Tox-Eval Bench + agent debate as Paper 1 core."
    print(f"  {verdict}")
    print(f"  Next action: {action}")

    # Save results to memory
    results = {
        "model_a_uniform":  {"mean_r": mean_r_u, "pooled_r": pool_r_u, "per_ab": per_u},
        "model_b_bfactor":  {"mean_r": mean_r_b, "pooled_r": pool_r_b, "per_ab": per_b},
        "construction_check": cc,
        "delta_mean_r": delta,
        "verdict": verdict,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "epochs": TRAIN_EPOCHS,
    }
    out = "experiments/phase1_4d_generation/ab_test_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
