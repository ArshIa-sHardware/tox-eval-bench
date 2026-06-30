"""
Structural CDR patch metrics for Tox-Eval Bench  (v2 — verified)
==================================================================
Computes SASA-weighted surface property metrics for CDR and framework
regions separately. Three critical fixes vs v1:

  FIX 1 — Chain detection: uses verified_chain_map.json (ANARCI-derived)
           instead of iterating all chains. Handles non-H/L naming, scFv,
           nanobodies, and multi-antibody structures.

  FIX 2 — Antigen stripping: SASA is computed on the Ab-only structure
           (VH + VL chains only). Antigen atoms previously occluded CDR
           surface area in holo structures, causing systematic underestimation.

  FIX 3 — CDR boundaries: uses get_cdr_residues() which maps ANARCI IMGT
           positions back to actual PDB residue IDs per structure, replacing
           the hardcoded residue-range assumption.

Also adds framework-region metrics for the negative control experiment
(Issue 20): if the signal is CDR-specific, framework aromaticity AUC ≈ 0.5.

Primary pre-registered metric: exp_aromatic_frac (CDR SASA-weighted F/W/Y).
"""
import os, sys, json, warnings
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path
import biotite.structure.io.pdb as pdb_io
import biotite.structure as struc

ROOT = Path(__file__).parent.parent
PDB_DIR  = ROOT / "data" / "sabdab" / "pdb_files"
DATA_DIR = ROOT / "data" / "tox_eval_bench"
sys.path.insert(0, str(ROOT / "scripts"))
from pdb_chain_utils import classify_chains, get_cdr_residues, get_framework_residues, extract_chain_seq

THREE_TO_ONE = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
    "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
    "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
}
AROM  = set('FWY')
HYDRO = set('AILMFWVY')
POS   = set('RK')
NEG   = set('DE')
IO_CONFIRMED = {
    'atezolizumab','avelumab','durvalumab',
    'nivolumab','pembrolizumab','cemiplimab',
    'ipilimumab','tremelimumab','dostarlimab',
}


def _load_ab_only_structure(pdb_path, vh_chain, vl_chain, scfv=False):
    """
    Load structure keeping only VH and VL chains (strips antigen).
    Returns biotite AtomArray.
    """
    f = pdb_io.PDBFile.read(str(pdb_path))
    s = pdb_io.get_structure(f, model=1)
    if hasattr(s, 'stack_depth'):
        s = s[0]
    aa = s[struc.filter_amino_acids(s)]

    if scfv:
        # scFv: VH and VL are the same chain
        keep = aa.chain_id == vh_chain
    else:
        chains_to_keep = {c for c in [vh_chain, vl_chain] if c is not None}
        keep = np.isin(aa.chain_id, list(chains_to_keep))

    return aa[keep]


def _residue_sasa(ab_structure, chain_id):
    """
    Compute per-residue SASA (Å²) for amino acids in chain_id,
    using the Ab-only structure (antigen already stripped).
    Returns dict: {pdb_res_id: sasa_value}.
    """
    atom_sasa = struc.sasa(ab_structure, vdw_radii="Single")
    chain_mask = ab_structure.chain_id == chain_id
    chain_atoms = ab_structure[chain_mask]
    chain_sasa  = atom_sasa[chain_mask]

    res_sasa = {}
    res_aa   = {}
    for i in range(len(chain_atoms)):
        rid  = int(chain_atoms.res_id[i])
        rname = chain_atoms.res_name[i]
        aa = THREE_TO_ONE.get(rname)
        if aa is None:
            continue
        res_sasa[rid] = res_sasa.get(rid, 0.0) + float(chain_sasa[i])
        res_aa[rid]   = aa

    return res_sasa, res_aa


def _patch_metrics(res_sasa, res_aa, res_id_set):
    """
    Compute SASA-weighted patch metrics for a given set of residue IDs.
    Returns dict of raw areas and fractions.
    """
    arom = hydro = pos = neg = total = 0.0
    nres = 0
    for rid in res_id_set:
        if rid not in res_sasa:
            continue
        s = res_sasa[rid]
        a = res_aa.get(rid, 'X')
        total += s
        nres  += 1
        if a in AROM:  arom  += s
        if a in HYDRO: hydro += s
        if a in POS:   pos   += s
        if a in NEG:   neg   += s

    if total == 0 or nres == 0:
        return None

    return {
        'aromatic_frac':    arom  / total,
        'hydrophobic_frac': hydro / total,
        'positive_frac':    pos   / total,
        'negative_frac':    neg   / total,
        'aromatic_area':    arom,
        'positive_area':    pos,
        'total_sasa':       total,
        'n_residues':       nres,
    }


def features_for_structure(pdb_path, chain_info=None, log_prefix=''):
    """
    Compute CDR and framework patch metrics for one PDB.

    chain_info: dict from verified_chain_map (optional; auto-detected if None)
    Returns dict or None on failure.
    """
    pdb_path = str(pdb_path)

    # --- Chain detection ---
    if chain_info is None:
        chain_info = classify_chains(pdb_path)

    vh_chain = chain_info.get('VH')
    vl_chain = chain_info.get('VL')
    is_scfv  = chain_info.get('scfv', False)
    is_nano  = chain_info.get('nanobody', False)

    if vh_chain is None and not is_nano:
        return None

    # --- Load Ab-only structure (antigen stripped) ---
    try:
        ab_struct = _load_ab_only_structure(pdb_path, vh_chain, vl_chain, scfv=is_scfv)
    except Exception as e:
        return None

    if len(ab_struct) == 0:
        return None

    # --- Process each Ab chain ---
    cdr_metrics_list = []
    fw_metrics_list  = []

    chains_to_process = []
    if vh_chain:
        chains_to_process.append((vh_chain, 'H'))
    if vl_chain and vl_chain != vh_chain:
        chains_to_process.append((vl_chain, 'L'))
    # scFv: process chain A twice with different CDR ranges
    if is_scfv and vh_chain == vl_chain:
        chains_to_process = [(vh_chain, 'H'), (vl_chain, 'L')]

    for chain_id, chain_type in chains_to_process:
        # ANARCI-verified CDR residue IDs for this chain
        cdr_res, imgt_map = get_cdr_residues(pdb_path, chain_id, chain_type)
        fw_res, _         = get_framework_residues(pdb_path, chain_id, chain_type)

        if not cdr_res:
            if log_prefix:
                print(f"{log_prefix}  no CDR residues for chain {chain_id}")
            continue

        # Per-residue SASA (Ab-only context — antigen stripped)
        res_sasa, res_aa = _residue_sasa(ab_struct, chain_id)

        cdr_m = _patch_metrics(res_sasa, res_aa, cdr_res)
        fw_m  = _patch_metrics(res_sasa, res_aa, fw_res)

        if cdr_m:
            cdr_metrics_list.append(cdr_m)
        if fw_m:
            fw_metrics_list.append(fw_m)

    if not cdr_metrics_list:
        return None

    # --- Aggregate across VH + VL ---
    def _agg(metrics_list, prefix):
        """Weighted average by total_sasa across chains."""
        weights = np.array([m['total_sasa'] for m in metrics_list])
        total_w = weights.sum()
        if total_w == 0:
            return {}
        out = {}
        for key in ('aromatic_frac','hydrophobic_frac','positive_frac',
                    'negative_frac','aromatic_area','positive_area','total_sasa'):
            vals = np.array([m[key] for m in metrics_list])
            if key.endswith('_frac'):
                # Weighted average of fractions
                out[f'{prefix}_{key}'] = float(np.dot(weights, vals) / total_w)
            else:
                out[f'{prefix}_{key}'] = float(vals.sum())
        out[f'{prefix}_n_residues'] = sum(m['n_residues'] for m in metrics_list)
        return out

    result = {}
    result.update(_agg(cdr_metrics_list, 'cdr'))
    result.update(_agg(fw_metrics_list,  'fw'))

    # Rename primary metric to match existing column name used downstream
    result['exp_aromatic_frac']    = result.pop('cdr_aromatic_frac', np.nan)
    result['exp_hydrophobic_frac'] = result.pop('cdr_hydrophobic_frac', np.nan)
    result['exp_positive_frac']    = result.pop('cdr_positive_frac', np.nan)
    result['exp_negative_frac']    = result.pop('cdr_negative_frac', np.nan)
    result['exp_aromatic_area']    = result.pop('cdr_aromatic_area', np.nan)
    result['exp_positive_area']    = result.pop('cdr_positive_area', np.nan)
    result['cdr_total_sasa']       = result.pop('cdr_total_sasa', np.nan)
    result['cdr_n_residues']       = result.pop('cdr_n_residues', np.nan)

    return result


def bootstrap_auc(y, scores, n=50000, seed=42):
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], scores[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def run_test(label_str, df, col, direction='greater'):
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    conf = df[df.label == 'confirmed'][col].dropna().values
    tol  = df[df.label == 'tolerated'][col].dropna().values
    if len(conf) < 3 or len(tol) < 3:
        return
    y    = np.r_[np.ones(len(conf)), np.zeros(len(tol))]
    vals = np.r_[conf, tol]
    auc  = roc_auc_score(y, vals)
    lo, hi = bootstrap_auc(y, vals)
    _, p = mannwhitneyu(conf, tol, alternative=direction)
    sig = '✓' if p < 0.05 else ' '
    print(f"  {sig} {col:35s} AUC={auc:.3f} CI=[{lo:.3f},{hi:.3f}] "
          f"p={p:.4f} n=({len(conf)},{len(tol)})")


def main():
    # Load verified chain map
    chain_map_path = DATA_DIR / "verified_chain_map.json"
    if not chain_map_path.exists():
        raise FileNotFoundError("Run pdb_chain_utils.py first to generate verified_chain_map.json")
    chain_map = json.load(open(chain_map_path))

    bench_df = pd.read_csv(DATA_DIR / "confirmatory_features.csv")
    # Remove faricimab (wrong PDB)
    bench_df = bench_df[bench_df['name'] != 'faricimab'].copy()
    print(f"Computing verified structural patches for {len(bench_df)} structures...\n")

    rows = []
    for _, row in bench_df.iterrows():
        name  = row['name']
        pdb   = str(row['pdb']).lower()
        label = row['label']
        path  = PDB_DIR / f"{pdb}.pdb"

        if not path.exists():
            print(f"  MISSING: {name}")
            continue

        ci = chain_map.get(name)
        if ci is None:
            print(f"  NO CHAIN MAP: {name}")
            continue

        try:
            feats = features_for_structure(str(path), chain_info=ci, log_prefix=f"  {name}")
        except Exception as e:
            print(f"  ERROR: {name}: {e}")
            continue

        if feats is None:
            print(f"  NO CDR: {name}")
            continue

        feats.update({'name': name, 'pdb': pdb, 'label': label})
        rows.append(feats)
        warns = ci.get('warnings', [])
        warn_str = f"  [{'; '.join(warns)}]" if warns else ''
        print(f"  ok {name:28s} aromatic={feats['exp_aromatic_frac']:.3f} "
              f"fw_aromatic={feats.get('fw_aromatic_frac', float('nan')):.3f}{warn_str}")

    df = pd.DataFrame(rows)
    out = DATA_DIR / "confirmatory_features_v2.csv"
    df.to_csv(out, index=False)
    n_conf = (df.label == 'confirmed').sum()
    n_tol  = (df.label == 'tolerated').sum()
    print(f"\nSaved {len(df)} rows → {out.name}  (confirmed={n_conf}, tolerated={n_tol})\n")

    print("=" * 70)
    print("CDR PATCH METRICS (antigen-stripped, ANARCI-verified CDR boundaries)")
    print("=" * 70)

    cdr_cols = ['exp_aromatic_frac','exp_hydrophobic_frac',
                'exp_positive_frac','exp_negative_frac']
    fw_cols  = ['fw_aromatic_frac','fw_hydrophobic_frac']

    print("\n  [UNCONTROLLED — all confirmed vs all tolerated]")
    for col in cdr_cols + fw_cols:
        if col in df.columns:
            run_test("uncontrolled", df, col)

    df_ctrl = df[~df['name'].isin(IO_CONFIRMED)].copy()
    print(f"\n  [CLASS-CONTROLLED — non-IO confirmed (n={( df_ctrl.label=='confirmed').sum()})]")
    for col in cdr_cols + fw_cols:
        if col in df_ctrl.columns:
            run_test("class-controlled", df_ctrl, col)

    # Comparison vs v1
    if (DATA_DIR / "confirmatory_features.csv").exists():
        old = pd.read_csv(DATA_DIR / "confirmatory_features.csv")
        old = old[old['name'] != 'faricimab']
        merged = df.merge(old[['name','exp_aromatic_frac']], on='name', suffixes=('_v2','_v1'))
        if len(merged) > 5:
            r = np.corrcoef(merged['exp_aromatic_frac_v2'], merged['exp_aromatic_frac_v1'])[0,1]
            print(f"\n  Pearson r(v2, v1) for exp_aromatic_frac: {r:.3f}  (n={len(merged)})")
            if r > 0.95:
                print("  HIGH r: antigen stripping had minimal effect (most structures were apo or weakly occluded)")
            elif r > 0.7:
                print("  MODERATE r: antigen stripping changed values for some structures")
            else:
                print("  LOW r: antigen occlusion was substantial — v1 results were biased")


if __name__ == '__main__':
    main()
