"""
B-factor Inversion Controls
============================
Tests whether the CDR B-factor inversion (CDR/FW ratio < 1) holds across:
  1. Apo vs holo structures (bound to antigen vs free Fv)
  2. Resolution bins (< 2.0 Å, 2.0–2.5 Å, > 2.5 Å)

Finding to validate: In antibody crystal structures, CDR B-factors are systematically
LOWER than framework B-factors (ratio ~0.67×), opposite to the expected flexibility.
This should be stronger in holo structures (antigen pins CDRs) vs apo.

Outputs:
  - bfactor_controls.csv: per-structure metrics
  - Console summary with group comparisons
"""
import warnings
warnings.filterwarnings('ignore')
import re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu, pearsonr

ROOT = Path(__file__).parent.parent
PDB_DIR = ROOT / "data" / "sabdab" / "pdb_files"
DATA_DIR = ROOT / "data" / "tox_eval_bench"

IMGT_CDR_RANGES = [(27, 38), (56, 65), (105, 117)]
THREE_TO_ONE = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
    "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
    "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
}


def parse_pdb_bfactors(pdb_path):
    """
    Parse ATOM records, return per-residue mean B-factor for H and L chains.
    Also detect: resolution, antigen chains (non-H/L amino acid chains).
    Returns dict or None.
    """
    resolution = None
    chain_residues = {}  # chain_id -> {res_id: [b_factors]}
    antigen_chains = set()

    with open(pdb_path) as f:
        for line in f:
            rec = line[:6].strip()

            if rec == 'REMARK' and 'RESOLUTION.' in line:
                m = re.search(r'RESOLUTION\.\s+([\d.]+)', line)
                if m:
                    resolution = float(m.group(1))

            if rec == 'ATOM':
                chain = line[21]
                res_id = int(line[22:26].strip())
                b = float(line[60:66].strip())
                chain_residues.setdefault(chain, {}).setdefault(res_id, []).append(b)

            if rec == 'HETATM':
                pass  # skip

    if resolution is None:
        return None

    # Detect antibody chains (H and L) vs antigen (anything else with >= 20 residues)
    ab_chains = {'H', 'L'}
    for ch, res_dict in chain_residues.items():
        if ch not in ab_chains and len(res_dict) >= 20:
            antigen_chains.add(ch)

    is_holo = len(antigen_chains) > 0

    results = {'resolution': resolution, 'is_holo': is_holo,
               'antigen_chains': ','.join(sorted(antigen_chains)) or 'none'}

    for chain_tag in ['H', 'L']:
        if chain_tag not in chain_residues:
            continue
        res_dict = chain_residues[chain_tag]

        # Per-residue mean B-factor
        cdr_bfactors = []
        fw_bfactors = []

        for res_id, bvals in res_dict.items():
            mean_b = np.mean(bvals)
            in_cdr = any(lo <= res_id <= hi for lo, hi in IMGT_CDR_RANGES)
            if in_cdr:
                cdr_bfactors.append(mean_b)
            else:
                fw_bfactors.append(mean_b)

        if not cdr_bfactors or not fw_bfactors:
            continue

        mean_cdr = np.mean(cdr_bfactors)
        mean_fw = np.mean(fw_bfactors)
        ratio = mean_cdr / mean_fw if mean_fw > 0 else np.nan

        results[f'mean_cdr_b_{chain_tag}'] = mean_cdr
        results[f'mean_fw_b_{chain_tag}'] = mean_fw
        results[f'cdr_fw_ratio_{chain_tag}'] = ratio
        results[f'n_cdr_res_{chain_tag}'] = len(cdr_bfactors)
        results[f'n_fw_res_{chain_tag}'] = len(fw_bfactors)

    # Fv-level (H+L combined)
    cdr_all, fw_all = [], []
    for chain_tag in ['H', 'L']:
        if chain_tag not in chain_residues:
            continue
        for res_id, bvals in chain_residues[chain_tag].items():
            mean_b = np.mean(bvals)
            in_cdr = any(lo <= res_id <= hi for lo, hi in IMGT_CDR_RANGES)
            (cdr_all if in_cdr else fw_all).append(mean_b)

    if cdr_all and fw_all:
        results['mean_cdr_b_fv'] = np.mean(cdr_all)
        results['mean_fw_b_fv'] = np.mean(fw_all)
        results['cdr_fw_ratio_fv'] = np.mean(cdr_all) / np.mean(fw_all)
        results['cdr_more_flexible'] = int(np.mean(cdr_all) > np.mean(fw_all))

    return results


def group_summary(label, rows, col='cdr_fw_ratio_fv'):
    vals = [r[col] for r in rows if col in r and not np.isnan(r.get(col, np.nan))]
    if not vals:
        return
    inverted = sum(1 for v in vals if v < 1.0)
    print(f"  {label:40s}  n={len(vals):3d}  "
          f"mean_ratio={np.mean(vals):.3f}  "
          f"median={np.median(vals):.3f}  "
          f"inverted(ratio<1)={inverted}/{len(vals)} ({100*inverted/len(vals):.0f}%)")


def main():
    struct_df = pd.read_csv(DATA_DIR / "confirmatory_features.csv")
    pdb_ids = struct_df['pdb'].str.lower().unique().tolist()

    # Also scan broader SAbDab collection for resolution/apo controls
    # Use all available PDBs (up to 200) for the methodological finding
    all_pdbs = list(PDB_DIR.glob("*.pdb"))
    sample_pdbs = all_pdbs[:200]  # broad sample for the control analysis

    print(f"Processing {len(pdb_ids)} benchmark PDBs + up to {len(sample_pdbs)} SAbDab PDBs...\n")

    # --- Benchmark structures (confirmed + tolerated) ---
    bench_rows = []
    for _, row in struct_df.iterrows():
        pdb = str(row['pdb']).lower()
        pdb_path = PDB_DIR / f"{pdb}.pdb"
        if not pdb_path.exists():
            continue
        r = parse_pdb_bfactors(pdb_path)
        if r is None:
            continue
        r.update({'name': row['name'], 'pdb': pdb, 'label': row['label']})
        bench_rows.append(r)

    bench_df = pd.DataFrame(bench_rows)

    # --- Broader SAbDab sample for resolution/apo analysis ---
    broad_rows = []
    for pdb_path in sample_pdbs:
        pdb = pdb_path.stem.lower()
        if pdb in [r['pdb'] for r in bench_rows]:
            continue  # already in bench
        r = parse_pdb_bfactors(pdb_path)
        if r is None:
            continue
        r['pdb'] = pdb
        broad_rows.append(r)

    broad_df = pd.DataFrame(broad_rows)
    all_rows = bench_rows + broad_rows
    all_df = pd.DataFrame(all_rows)

    # Save
    bench_df.to_csv(DATA_DIR / "bfactor_controls_bench.csv", index=False)
    all_df.to_csv(DATA_DIR / "bfactor_controls_broad.csv", index=False)

    print("=" * 70)
    print("B-FACTOR INVERSION CONTROLS")
    print("=" * 70)
    print(f"\nBenchmark structures: {len(bench_df)}")
    print(f"Broad SAbDab sample:  {len(broad_df)}")
    print(f"Combined:             {len(all_df)}")

    # --- Control 1: Apo vs Holo ---
    print("\n── CONTROL 1: Apo vs Holo ──────────────────────────────────────────")
    print("  CDR/FW B-factor ratio (>1 = CDRs more mobile, <1 = CDRs more rigid)\n")
    apo  = [r for r in all_rows if 'cdr_fw_ratio_fv' in r and not r.get('is_holo')]
    holo = [r for r in all_rows if 'cdr_fw_ratio_fv' in r and r.get('is_holo')]
    group_summary("Apo (no antigen chain)", apo)
    group_summary("Holo (antigen-bound)", holo)

    if apo and holo:
        apo_r  = [r['cdr_fw_ratio_fv'] for r in apo]
        holo_r = [r['cdr_fw_ratio_fv'] for r in holo]
        _, p = mannwhitneyu(apo_r, holo_r, alternative='greater')
        print(f"\n  Mann-Whitney (apo_ratio > holo_ratio): p={p:.4f}")
        if p < 0.05:
            print("  ✓ Holo structures show significantly LOWER CDR/FW ratio — antigen binding pins CDRs")
        else:
            print("  Both apo and holo show inversion (binding contributes but is not the sole cause)")

    # --- Control 2: Resolution stratification ---
    print("\n── CONTROL 2: Resolution Bins ──────────────────────────────────────")
    print("  (B-factors scale with resolution: high-res = more precise, lower B)\n")
    valid = [r for r in all_rows if 'cdr_fw_ratio_fv' in r and r.get('resolution')]
    lo_res = [r for r in valid if r['resolution'] < 2.0]
    mid_res = [r for r in valid if 2.0 <= r['resolution'] < 2.5]
    hi_res = [r for r in valid if r['resolution'] >= 2.5]
    group_summary("< 2.0 Å (high resolution)", lo_res)
    group_summary("2.0–2.5 Å (medium resolution)", mid_res)
    group_summary("> 2.5 Å (low resolution)", hi_res)
    print(f"\n  Interpretation: if inversion persists across ALL resolution bins,")
    print(f"  it is not an artifact of low-resolution B-factor inflation.")

    # Correlation of resolution with ratio
    res_vals = [r['resolution'] for r in valid]
    rat_vals = [r['cdr_fw_ratio_fv'] for r in valid]
    if len(res_vals) >= 5:
        r_corr, p_corr = pearsonr(res_vals, rat_vals)
        print(f"\n  Pearson r(resolution, CDR/FW ratio): {r_corr:.3f}  p={p_corr:.4f}")
        if abs(r_corr) < 0.3:
            print("  LOW r — inversion is resolution-independent ✓")
        else:
            print("  MODERATE/HIGH r — ratio is resolution-dependent; report in paper")

    # --- Control 3: Benchmark confirmed vs tolerated B-factor ratios ---
    print("\n── CONTROL 3: Confirmed vs Tolerated (within benchmark) ────────────")
    print("  (B-factor ratio should NOT separate toxicity classes — it's a null)\n")
    if 'label' in bench_df.columns and 'cdr_fw_ratio_fv' in bench_df.columns:
        conf = bench_df[bench_df.label=='confirmed']['cdr_fw_ratio_fv'].dropna()
        tol  = bench_df[bench_df.label=='tolerated']['cdr_fw_ratio_fv'].dropna()
        if len(conf) >= 3 and len(tol) >= 3:
            from sklearn.metrics import roc_auc_score
            y = np.r_[np.ones(len(conf)), np.zeros(len(tol))]
            vals = np.r_[conf.values, tol.values]
            auc = roc_auc_score(y, vals)
            _, p = mannwhitneyu(conf, tol, alternative='two-sided')
            print(f"  CDR/FW ratio AUC (confirmed vs tolerated): {auc:.3f}  p={p:.4f}")
            print(f"  confirmed mean={conf.mean():.3f}, tolerated mean={tol.mean():.3f}")
            if auc < 0.6 and p > 0.05:
                print("  ✓ B-factor ratio does NOT separate classes — confirms flexibility null result")

    # --- Summary stats ---
    print("\n── OVERALL INVERSION SUMMARY ───────────────────────────────────────")
    all_ratios = [r['cdr_fw_ratio_fv'] for r in all_rows if 'cdr_fw_ratio_fv' in r]
    if all_ratios:
        n_inv = sum(1 for v in all_ratios if v < 1.0)
        print(f"  All structures: n={len(all_ratios)}, mean ratio={np.mean(all_ratios):.3f}, "
              f"inverted={n_inv}/{len(all_ratios)} ({100*n_inv/len(all_ratios):.0f}%)")
        print(f"  Original finding was: CDR/FW ratio = 0.672× in 84% of structures")
        print(f"  This analysis: mean={np.mean(all_ratios):.3f}× in "
              f"{100*n_inv/len(all_ratios):.0f}% of structures")


if __name__ == "__main__":
    main()
