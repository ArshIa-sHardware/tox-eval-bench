"""
Spatial Aggregation Propensity (SAP) for Tox-Eval Bench
=========================================================
Implements SAP (Chennamsetty et al. 2009, PNAS) restricted to CDR residues.

SAP(i) = sum over j within 5Å of residue i:
             SASA(j) / SASA_max(j)   if residue j is hydrophobic
           else 0

Hydrophobic residues: A, I, L, M, F, W, V, Y (standard SAP definition).
CDR-SAP = sum of SAP(i) for i in CDR residues / (number of CDR residues)

Also computes:
  - cdr_hydrophobic_sasa: raw CDR hydrophobic SASA (simpler baseline)
  - cdr_charge_asym: |positive_sasa - negative_sasa| / total_cdr_sasa
  - net_cdr_charge: (positive - negative) patch score

Then runs the same AUC/bootstrap/Mann-Whitney pipeline as the aromaticity analysis.
"""
import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
import sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
import biotite.structure.io.pdb as pdb_io
import biotite.structure as struc

ROOT = Path(__file__).parent.parent
PDB_DIR = ROOT / "data" / "sabdab" / "pdb_files"
DATA_DIR = ROOT / "data" / "tox_eval_bench"

THREE_TO_ONE = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
    "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
    "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
}
# Standard SAP hydrophobic set (Chennamsetty 2009)
HYDRO_SAP = set('AILMFWVY')
POS = set('RK'); NEG = set('DE')
AROM = set('FWY')

# Max SASA per residue type (Å², extended Gly-X-Gly values, Miller 1987)
MAX_SASA = {
    'A':113,'R':241,'N':158,'D':151,'C':140,'Q':189,'E':183,'G':85,
    'H':194,'I':182,'L':180,'K':211,'M':204,'F':218,'P':143,'S':122,
    'T':146,'W':259,'Y':229,'V':160,
}
IMGT_CDR_RANGES = [(27,38),(56,65),(105,117)]

IO_CONFIRMED = {
    'atezolizumab','avelumab','durvalumab',
    'nivolumab','pembrolizumab','cemiplimab',
    'ipilimumab','tremelimumab','dostarlimab',
}


def load_structure(pdb_path):
    f = pdb_io.PDBFile.read(str(pdb_path))
    s = pdb_io.get_structure(f, model=1)
    return s[struc.filter_amino_acids(s)]


def get_cdr_mask_anarci(structure, chain_id):
    """Return boolean mask over structure atoms for CDR residues in chain_id."""
    chain_atoms = structure[structure.chain_id == chain_id]
    if len(chain_atoms) == 0:
        return np.zeros(len(structure), dtype=bool)
    # Get unique residue ids in this chain
    res_ids = np.unique(chain_atoms.res_id)
    # Use IMGT ranges as proxy (residue numbering in SAbDab PDBs is IMGT-like for H/L)
    cdr_res = set()
    for rid in res_ids:
        for lo, hi in IMGT_CDR_RANGES:
            if lo <= rid <= hi:
                cdr_res.add(rid)
    mask = np.array([
        (structure.chain_id[i] == chain_id and structure.res_id[i] in cdr_res)
        for i in range(len(structure))
    ])
    return mask


def compute_sap(structure, cdr_mask, radius=5.0):
    """
    Compute SAP for CDR residues.
    SAP(i) = sum_{j: |r_j - r_i| < radius} (SASA_j/SASA_max_j) * [j is hydrophobic]
    Returns mean SAP over CDR residues (normalized per-residue score).
    """
    # Per-atom SASA
    atom_sasa = struc.sasa(structure, vdw_radii="Single")
    coords = structure.coord  # (N, 3)

    # Per-residue SASA (sum atoms in same residue)
    res_keys = list(zip(structure.chain_id, structure.res_id))
    unique_res = list(dict.fromkeys(res_keys))  # preserve order
    res_sasa = {}
    for key in unique_res:
        m = np.array([r == key for r in res_keys])
        res_sasa[key] = atom_sasa[m].sum()

    # Residue type for each unique residue
    res_type = {}
    for key in unique_res:
        m = np.array([r == key for r in res_keys])
        rname = structure.res_name[m][0]
        res_type[key] = THREE_TO_ONE.get(rname, 'X')

    # CDR residue keys
    cdr_res_keys = set()
    for i, (in_cdr, key) in enumerate(zip(cdr_mask, res_keys)):
        if in_cdr:
            cdr_res_keys.add(key)

    if not cdr_res_keys:
        return np.nan, np.nan, np.nan, np.nan

    # For each CDR residue, compute SAP contribution
    sap_per_res = []
    cdr_hydro_sasa = 0.0
    cdr_pos_sasa = 0.0
    cdr_neg_sasa = 0.0
    cdr_total_sasa = 0.0

    for key in unique_res:
        if key not in cdr_res_keys:
            continue
        aa = res_type[key]
        rsasa = res_sasa[key]
        cdr_total_sasa += rsasa
        if aa in HYDRO_SAP:
            cdr_hydro_sasa += rsasa
        if aa in POS:
            cdr_pos_sasa += rsasa
        if aa in NEG:
            cdr_neg_sasa += rsasa

        # Get centroid of this residue's atoms
        m = np.array([r == key for r in res_keys])
        centroid = coords[m].mean(axis=0)

        # Find all atoms within radius
        dists = np.linalg.norm(coords - centroid, axis=1)
        nbr_mask = dists <= radius

        sap_i = 0.0
        seen_nbr = set()
        for j in np.where(nbr_mask)[0]:
            nbr_key = res_keys[j]
            if nbr_key in seen_nbr:
                continue
            seen_nbr.add(nbr_key)
            nbr_aa = res_type.get(nbr_key, 'X')
            if nbr_aa in HYDRO_SAP:
                nbr_sasa = res_sasa.get(nbr_key, 0.0)
                smax = MAX_SASA.get(nbr_aa, 200.0)
                sap_i += nbr_sasa / smax
        sap_per_res.append(sap_i)

    n_cdr = len(cdr_res_keys)
    sap_score = np.mean(sap_per_res) if sap_per_res else np.nan
    hydro_frac = cdr_hydro_sasa / cdr_total_sasa if cdr_total_sasa > 0 else np.nan
    charge_asym = abs(cdr_pos_sasa - cdr_neg_sasa) / cdr_total_sasa if cdr_total_sasa > 0 else np.nan

    return sap_score, hydro_frac, charge_asym, n_cdr


def features_for_pdb(pdb_path):
    try:
        s = load_structure(pdb_path)
    except Exception as e:
        return None

    chains = np.unique(s.chain_id)
    # Try H and L chains; fall back to first two chains
    h_chain = 'H' if 'H' in chains else (chains[0] if len(chains) > 0 else None)
    l_chain = 'L' if 'L' in chains else (chains[1] if len(chains) > 1 else None)

    results = {}
    for cname, tag in [(h_chain, 'H'), (l_chain, 'L')]:
        if cname is None:
            continue
        cdr_mask = get_cdr_mask_anarci(s, cname)
        if cdr_mask.sum() == 0:
            continue
        sap, hydro_frac, charge_asym, n_cdr = compute_sap(s, cdr_mask)
        results[f'sap_{tag}'] = sap
        results[f'hydro_frac_{tag}'] = hydro_frac
        results[f'charge_asym_{tag}'] = charge_asym
        results[f'n_cdr_{tag}'] = n_cdr

    if not results:
        return None

    # Combined Fv SAP: mean of H and L
    sap_vals = [v for k, v in results.items() if k.startswith('sap_') and not np.isnan(v)]
    results['sap_fv'] = np.mean(sap_vals) if sap_vals else np.nan
    hydro_vals = [v for k, v in results.items() if k.startswith('hydro_frac_') and not np.isnan(v)]
    results['hydro_frac_fv'] = np.mean(hydro_vals) if hydro_vals else np.nan

    return results


def bootstrap_auc(y, scores, n=5000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], scores[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def run_test(label_str, df, col):
    conf = df[df.label == 'confirmed'][col].dropna().values
    tol  = df[df.label == 'tolerated'][col].dropna().values
    if len(conf) < 3 or len(tol) < 3:
        print(f"    {col}: skipped (n_conf={len(conf)}, n_tol={len(tol)})")
        return
    y = np.r_[np.ones(len(conf)), np.zeros(len(tol))]
    vals = np.r_[conf, tol]
    auc = roc_auc_score(y, vals)
    lo, hi = bootstrap_auc(y, vals)
    _, p = mannwhitneyu(conf, tol, alternative='greater')
    sig = '✓' if p < 0.05 else ' '
    print(f"    {sig} {col:30s} AUC={auc:.3f}  CI=[{lo:.3f},{hi:.3f}]  "
          f"p={p:.4f}  n=({len(conf)},{len(tol)})")


def main():
    struct_df = pd.read_csv(DATA_DIR / "confirmatory_features.csv")
    print(f"Computing SAP for {len(struct_df)} antibodies...")

    rows = []
    for _, row in struct_df.iterrows():
        pdb = str(row['pdb']).lower()
        pdb_path = PDB_DIR / f"{pdb}.pdb"
        if not pdb_path.exists():
            print(f"  MISSING: {pdb}.pdb")
            continue
        feats = features_for_pdb(pdb_path)
        if feats is None:
            print(f"  FAILED:  {pdb}")
            continue
        feats.update({'name': row['name'], 'pdb': pdb,
                      'label': row['label'],
                      'exp_aromatic_frac': row['exp_aromatic_frac']})
        rows.append(feats)
        print(f"  ok: {row['name']:30s} SAP_Fv={feats.get('sap_fv', float('nan')):.3f}")

    df = pd.DataFrame(rows)
    out = DATA_DIR / "aggregation_propensity.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} rows to {out.name}")
    print(f"  confirmed: {(df.label=='confirmed').sum()}, "
          f"tolerated: {(df.label=='tolerated').sum()}")

    metrics = ['sap_fv', 'sap_H', 'sap_L', 'hydro_frac_fv', 'charge_asym_H',
               'exp_aromatic_frac']

    print("\n" + "="*70)
    print("AGGREGATION PROPENSITY RESULTS")
    print("="*70)

    print("\n  [UNCONTROLLED]")
    for m in metrics:
        if m in df.columns:
            run_test("uncontrolled", df, m)

    df_ctrl = df[~df['name'].isin(IO_CONFIRMED)].copy()
    print(f"\n  [CLASS-CONTROLLED (non-IO, n_conf={( df_ctrl.label=='confirmed').sum()})]")
    for m in metrics:
        if m in df_ctrl.columns:
            run_test("class-controlled", df_ctrl, m)

    # Correlation: SAP vs aromaticity
    both = df[['sap_fv','exp_aromatic_frac']].dropna()
    if len(both) >= 5:
        r = np.corrcoef(both['sap_fv'], both['exp_aromatic_frac'])[0,1]
        print(f"\n  Pearson r(SAP_Fv, aromaticity): {r:.3f}  (n={len(both)})")
        if r > 0.7:
            print("  HIGH r — SAP and aromaticity are redundant signals (same underlying feature).")
        elif r > 0.4:
            print("  MODERATE r — partially overlapping but distinct signals.")
        else:
            print("  LOW r — SAP and aromaticity are independent signals. Both contribute.")


if __name__ == "__main__":
    main()
