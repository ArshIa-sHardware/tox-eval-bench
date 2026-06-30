"""
Phase 1: Train the 4D Conformational Flow Matching model on real SAbDab structures.

Production-ready: seed, train/val split, EMA, LR warmup+cosine, AMP, checkpoint resume,
loss curve saving, real-sequence physicality check.

Usage:
    # Dev run — 500 structures, 30 epochs
    python experiments/phase1_4d_generation/train.py --max_structures 500 --epochs 30

    # Full training run (Colab A100)
    python experiments/phase1_4d_generation/train.py --config configs/colab_full.yaml \
        --max_structures 12000 --epochs 200 --device cuda --seed 42

    # Resume after session timeout
    python experiments/phase1_4d_generation/train.py --config configs/colab_full.yaml \
        --max_structures 12000 --epochs 200 --device cuda --seed 42 --resume
"""

import sys
import os
import json
import argparse
import yaml
import numpy as np
import torch

try:
    from ema_pytorch import EMA
    HAS_EMA = True
except ImportError:
    HAS_EMA = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.generation import Flow4DScoreNetwork, ConformationalFlowMatcher
from src.data.sabdab_loader import SAbDabDataset
from src.evaluation import ensemble_rmsd_variance


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_dataset_by_pdb(dataset: "SAbDabDataset", val_frac: float = 0.1, seed: int = 42):
    """
    Split by unique PDB code so the same antibody crystal never appears in both
    train and val. SAbDab often has multiple rows per PDB (different chain combos);
    this ensures all of them land in the same split.

    This prevents the most common leakage in SAbDab and is appropriate for workshop
    and main-track paper submission. For additional rigor, upgrade to MMseqs2 at
    40% CDR sequence identity to also separate antibodies from the same clone.
    """
    from collections import defaultdict
    pdb_to_indices: dict = defaultdict(list)
    for i, entry in enumerate(dataset.entries):
        pdb_to_indices[entry["pdb"]].append(i)

    unique_pdbs = list(pdb_to_indices.keys())
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(len(unique_pdbs))

    n_val_pdbs = max(1, int(len(unique_pdbs) * val_frac))
    val_pdb_set   = {unique_pdbs[i] for i in shuffled[:n_val_pdbs]}
    train_pdb_set = {unique_pdbs[i] for i in shuffled[n_val_pdbs:]}

    train_idx = [i for pdb, idxs in pdb_to_indices.items() if pdb in train_pdb_set for i in idxs]
    val_idx   = [i for pdb, idxs in pdb_to_indices.items() if pdb in val_pdb_set   for i in idxs]
    return train_idx, val_idx


def make_batch(dataset: SAbDabDataset, indices: list, batch_size: int, device: torch.device):
    chosen = np.random.choice(indices, size=min(batch_size, len(indices)), replace=False)
    coords_list, res_list, region_list = [], [], []
    for i in chosen:
        coords, res_idx, region = dataset[i]
        coords_list.append(torch.from_numpy(coords))
        res_list.append(torch.from_numpy(res_idx))
        region_list.append(torch.from_numpy(region))
    return (
        torch.stack(coords_list).to(device),
        torch.stack(res_list).to(device),
        torch.stack(region_list).to(device),
    )


def make_warmup_cosine_schedule(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup to peak LR, then cosine decay to 1% of peak."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(config: dict, device: torch.device, max_structures: int,
          resume: bool = False, seed: int = 42,
          ckpt_dir: str = "experiments/phase1_4d_generation/checkpoints",
          download_missing: bool = True):

    # ── Reproducibility ──────────────────────────────────────────────────────────
    set_seed(seed)

    # ── Load data ────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("Loading SAbDab dataset...")
    dataset = SAbDabDataset(
        data_dir="data/sabdab",
        resolution_cutoff=float(config["data"]["resolution_cutoff"]),
        max_residues=config["model"]["n_residues"],
        max_entries=max_structures,
        download_missing=download_missing,
    )
    print(f"Loaded {len(dataset)} real antibody structures")

    if len(dataset) == 0:
        print("ERROR: No structures loaded. Check data/sabdab/ directory.")
        return

    # ── Train / Val split ────────────────────────────────────────────────────────
    train_idx, val_idx = split_dataset_by_pdb(dataset, val_frac=0.1, seed=seed)
    print(f"Split: {len(train_idx)} train / {len(val_idx)} val  (by unique PDB code)")

    # ── Build model ──────────────────────────────────────────────────────────────
    model = Flow4DScoreNetwork(
        n_residues=config["model"]["n_residues"],
        d_model=config["model"]["d_model"],
        n_egnn_layers=config["model"]["n_egnn_layers"],
        T=config["model"]["T"],
        n_temporal_heads=config["model"]["n_temporal_heads"],
        dropout=config["model"]["dropout"],
        grad_checkpoint=config["model"].get("grad_checkpoint", False),
    ).to(device)

    fm = ConformationalFlowMatcher(
        model,
        temporal_loss_weight=config["training"]["temporal_loss_weight"],
        coord_std=float(dataset.coord_std.mean()),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["training"]["learning_rate"])
    )

    n_epochs = config["training"]["n_epochs"]
    batch_size = config["training"]["batch_size"]
    n_batches = max(1, len(train_idx) // batch_size)
    total_steps = n_epochs * n_batches
    warmup_steps = min(500, total_steps // 10)
    scheduler = make_warmup_cosine_schedule(optimizer, warmup_steps, total_steps)

    # EMA of model weights (beta=0.9999 is standard for protein structure generation)
    if HAS_EMA:
        ema = EMA(model, beta=0.9999, update_every=1)
        print("EMA enabled (beta=0.9999)")
    else:
        ema = None
        print("WARNING: ema_pytorch not installed — run: pip install ema-pytorch")

    # Mixed precision (robust to torch-version GradScaler API change)
    use_amp = (device.type == "cuda")
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None

    # ── Checkpoint setup ─────────────────────────────────────────────────────────
    # ckpt_dir should point to Google Drive on Colab so checkpoints survive a
    # session timeout (Colab's local /content disk is wiped when the VM recycles).
    os.makedirs(ckpt_dir, exist_ok=True)
    resume_path = os.path.join(ckpt_dir, "flow4d_resume.pt")
    print(f"Checkpoints  : {ckpt_dir}")

    start_epoch = 1
    best_val_loss = float("inf")
    loss_history: dict = {"train": [], "val": []}

    if resume and os.path.exists(resume_path):
        print(f"Resuming from {resume_path}...")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler and "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        if ema and "ema_state" in ckpt:
            ema.load_state_dict(ckpt["ema_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        loss_history = ckpt.get("loss_history", {"train": [], "val": []})
        print(f"Resumed from epoch {ckpt['epoch']} (best val={best_val_loss:.4f})")

    print(f"\nModel params : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device       : {device} | AMP: {use_amp} | T={config['model']['T']}")
    print(f"Epochs       : {n_epochs} | Batch: {batch_size} | Steps/epoch: {n_batches}")
    print(f"LR warmup    : {warmup_steps} steps | Total steps: {total_steps}")
    print("=" * 60 + "\n")

    # ── Training loop ────────────────────────────────────────────────────────────
    for epoch in range(start_epoch, n_epochs + 1):
        model.train()
        epoch_total, epoch_fm, epoch_temp = 0.0, 0.0, 0.0

        for _ in range(n_batches):
            x1, h, region = make_batch(dataset, train_idx, batch_size, device)
            optimizer.zero_grad()

            if use_amp:
                with torch.autocast("cuda"):
                    losses = fm.compute_loss(x1, h, region=region)
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                losses = fm.compute_loss(x1, h, region=region)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            if ema:
                ema.update()

            epoch_total += losses["loss"].item()
            epoch_fm    += losses["fm_loss"]
            epoch_temp  += losses["temporal_loss"]

        avg_train = epoch_total / n_batches

        # ── Validation pass (EMA weights via fm.model swap) ───────────────────────
        # NOTE: fm holds a fixed reference to the live model, so we must swap
        # fm.model to the EMA model to actually validate with EMA weights.
        eval_model = ema.ema_model if ema else model
        eval_model.eval()
        train_model_ref, fm.model = fm.model, eval_model
        val_total = 0.0
        n_val_batches = max(1, len(val_idx) // batch_size)
        with torch.no_grad():
            for _ in range(n_val_batches):
                xv, hv, rv = make_batch(dataset, val_idx, batch_size, device)
                if use_amp:
                    with torch.autocast("cuda"):
                        vl = fm.compute_loss(xv, hv, region=rv)
                else:
                    vl = fm.compute_loss(xv, hv, region=rv)
                val_total += vl["loss"].item()
        fm.model = train_model_ref   # restore live model for next epoch's training
        avg_val = val_total / n_val_batches

        loss_history["train"].append(avg_train)
        loss_history["val"].append(avg_val)

        if epoch % 5 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:4d} | "
                f"train={avg_train:.4f} | val={avg_val:.4f} | "
                f"fm={epoch_fm/n_batches:.4f} | temp={epoch_temp/n_batches:.4f} | "
                f"lr={lr_now:.2e}"
            )

        # Save best checkpoint by validation loss
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            save_model = ema.ema_model if ema else model
            torch.save(save_model.state_dict(), os.path.join(ckpt_dir, "flow4d_best.pt"))

        # Save resume checkpoint every 10 epochs (protects against session timeout)
        if epoch % 10 == 0:
            resume_ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "loss_history": loss_history,
            }
            if scaler:
                resume_ckpt["scaler_state"] = scaler.state_dict()
            if ema:
                resume_ckpt["ema_state"] = ema.state_dict()
            torch.save(resume_ckpt, resume_path)
            with open(os.path.join(ckpt_dir, "loss_history.json"), "w") as f:
                json.dump(loss_history, f, indent=2)
            print(f"  [checkpoint saved at epoch {epoch}]")

    # ── Final saves ──────────────────────────────────────────────────────────────
    final_model = ema.ema_model if ema else model
    torch.save(final_model.state_dict(), os.path.join(ckpt_dir, "flow4d_final.pt"))

    norm_stats = {
        "coord_mean": dataset.coord_mean.tolist(),
        "coord_std":  dataset.coord_std.tolist(),
    }
    with open(os.path.join(ckpt_dir, "norm_stats.json"), "w") as f:
        json.dump(norm_stats, f, indent=2)
    with open(os.path.join(ckpt_dir, "loss_history.json"), "w") as f:
        json.dump(loss_history, f, indent=2)

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to {ckpt_dir}/")

    # ── Physicality check (real antibody from val set) ───────────────────────────
    print("\nRunning physicality check on generated ensemble (real antibody sequence)...")
    eval_model = ema.ema_model if ema else model
    eval_model.eval()
    fm.model = eval_model   # generate the ensemble from EMA weights

    _, h_real = dataset[val_idx[0]]
    h_test = torch.from_numpy(h_real).unsqueeze(0).to(device)  # [1, N]
    res_mask = (h_real != 0)                                   # exclude padding from RMSD

    with torch.no_grad():
        ensemble = fm.sample(h_test, n_steps=50)

    ensemble_np = ensemble[0].cpu().numpy()   # [T, N, 3] in normalized space
    ensemble_ang = np.stack(
        [dataset.denormalize(ensemble_np[t]) for t in range(ensemble_np.shape[0])]
    )

    stats = ensemble_rmsd_variance(ensemble_ang, mask=res_mask)
    print(f"  Mean pairwise RMSD : {stats['mean_pairwise_rmsd']:.3f} Å")
    print(f"  Std  pairwise RMSD : {stats['std_pairwise_rmsd']:.3f} Å")
    print(f"  Verdict            : {stats['verdict']}")
    print(f"  Physicality passed : {stats['physicality_check_passed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_structures", type=int, default=500,
                        help="500 for dev, 12000 for full training")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last saved checkpoint (flow4d_resume.pt)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt_dir", default="experiments/phase1_4d_generation/checkpoints",
                        help="Where to save checkpoints. On Colab, set to a Google Drive "
                             "path so checkpoints survive a session timeout.")
    parser.add_argument("--no_download", action="store_true",
                        help="Never download PDBs from RCSB; train only on already-cached "
                             "structures. Use this on a paid GPU so it never idles downloading.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.epochs:
        config["training"]["n_epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size

    device = torch.device(args.device) if args.device else get_device()
    train(config, device, args.max_structures, resume=args.resume, seed=args.seed,
          ckpt_dir=args.ckpt_dir, download_missing=not args.no_download)
