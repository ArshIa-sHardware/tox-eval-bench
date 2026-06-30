"""
Compute CDR biophysical features (charge, hydrophobicity, aromaticity) for
Tox-Eval Bench structures and test class separation.

Motivation: polyreactivity / immunogenicity / fast clearance are linked in the
literature (Raybould TAP, Boswell, Sharma) to CDR positive-charge patches and
surface hydrophobicity — a stronger structural prior than raw flexibility.

Extracts all six CDRs via IMGT numbering from ANARCI, computes per-antibody
features, then runs the same confirmed-vs-tolerated separation test as the
flexibility analysis.
"""
import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
import sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser, PPBuilder
from anarci import anarci

ROOT = Path(__file__).parent.parent
PDB_DIR = ROOT / "data" / "sabdab" / "pdb_files"
DATA_DIR = ROOT / "data" / "tox_eval_bench"

# IMGT CDR ranges (inclusive)
IMGT_CDRS = {'CDR1': (27, 38), 'CDR2': (56, 65), 'CDR3': (105, 117)}

# Kyte-Doolittle hydrophobicity
KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
      'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
      'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
POS = set('RK'); NEG = set('DE'); AROM = set('FWY')


def chain_sequences(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('x', pdb_path)
    ppb = PPBuilder()
    seqs = {}
    for chain in structure[0]:
        s = "".join(str(pp.get_sequence()) for pp in ppb.build_peptides(chain))
        if len(s) > 50:
            seqs[chain.id] = s
    return seqs


def extract_cdrs(seq):
    """Return dict of CDR1/2/3 sequences for one chain via ANARCI IMGT, or None."""
    try:
        res, _, _ = anarci([('A', seq)], scheme='imgt', output=False)
    except Exception:
        return None
    if not res or not res[0]:
        return None
    numbering = res[0][0][0]  # list of ((pos, ins), aa)
    cdrs = {}
    for name, (lo, hi) in IMGT_CDRS.items():
        aas = [aa for (pos, ins), aa in numbering if lo <= pos <= hi and aa != '-']
        cdrs[name] = "".join(aas)
    return cdrs


def features_from_cdrs(all_cdrs):
    """all_cdrs: concatenated CDR string across H+L. Returns feature dict."""
    seq = all_cdrs
    n = max(len(seq), 1)
    pos = sum(1 for a in seq if a in POS)
    neg = sum(1 for a in seq if a in NEG)
    arom = sum(1 for a in seq if a in AROM)
    kd = sum(KD.get(a, 0) for a in seq)
    return {
        'cdr_len': len(seq),
        'cdr_net_charge': pos - neg,
        'cdr_pos_count': pos,
        'cdr_pos_frac': pos / n,
        'cdr_neg_count': neg,
        'cdr_arom_frac': arom / n,
        'cdr_hydrophobicity': kd,
        'cdr_hydrophobicity_per_res': kd / n,
    }


def run_on_pdb(pdb_path):
    seqs = chain_sequences(pdb_path)
    if not seqs:
        return None
    all_cdr_str = ""
    n_chains = 0
    for cid, s in seqs.items():
        cdrs = extract_cdrs(s)
        if cdrs:
            all_cdr_str += cdrs['CDR1'] + cdrs['CDR2'] + cdrs['CDR3']
            n_chains += 1
    if n_chains == 0:
        return None
    return features_from_cdrs(all_cdr_str)


def main():
    # Principled class definitions
    bench = json.load(open(DATA_DIR / "tox_eval_bench.json"))
    flex = pd.read_csv(DATA_DIR / "itsflexible_results.csv")
    pdb_map = {e['antibody_name']: e['pdb_id'] for e in bench if e.get('pdb_id')}

    CONFIRMED = [n for n in flex['antibody_name']
                 if next((e for e in bench if e['antibody_name']==n), {}).get('toxicity_label')=='FAERS-signal-confirmed']
    # principled tolerated (no on-axis BBW); cetuximab removed
    TOLERATED = {'bevacizumab':'7v5n','canakinumab':'4g5z','panitumumab':'5sx5',
                 'natalizumab':'6fg1','dupilumab':'6wg8','ofatumumab':'3giz','belimumab':'5y9k'}
    for n in CONFIRMED:
        pdb_map.setdefault(n, pdb_map.get(n))
    pdb_map.update(TOLERATED)

    rows = []
    for name in CONFIRMED + list(TOLERATED.keys()):
        pdb = pdb_map.get(name)
        if not pdb:
            continue
        p = PDB_DIR / f"{pdb.lower()}.pdb"
        if not p.exists():
            continue
        feats = run_on_pdb(str(p))
        if feats is None:
            print(f"  {name} ({pdb}): CDR extraction failed")
            continue
        label = 'confirmed' if name in CONFIRMED else 'tolerated'
        feats.update({'name': name, 'pdb': pdb, 'label': label})
        rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "cdr_biophysical_features.csv", index=False)
    print(f"\nComputed features for {len(df)} structures "
          f"({(df.label=='confirmed').sum()} confirmed, {(df.label=='tolerated').sum()} tolerated)")

    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    feat_cols = ['cdr_net_charge','cdr_pos_count','cdr_pos_frac','cdr_neg_count',
                 'cdr_arom_frac','cdr_hydrophobicity','cdr_hydrophobicity_per_res','cdr_len']
    print(f"\n{'feature':28s} {'conf_med':>9s} {'tol_med':>9s} {'AUC':>6s} {'p':>8s}")
    print("-"*70)
    results = []
    c = df[df.label=='confirmed']; t = df[df.label=='tolerated']
    for col in feat_cols:
        cv, tv = c[col].values, t[col].values
        # two-sided then report direction
        u,p = mannwhitneyu(cv, tv, alternative='two-sided')
        y = np.r_[np.ones(len(cv)), np.zeros(len(tv))]
        auc = roc_auc_score(y, np.r_[cv,tv])
        results.append((col, auc, p))
        print(f"{col:28s} {np.median(cv):9.3f} {np.median(tv):9.3f} {auc:6.3f} {p:8.4f}")

    best = max(results, key=lambda r: abs(r[1]-0.5))
    print(f"\nStrongest separator: {best[0]}  AUC={best[1]:.3f}  p={best[2]:.4f}")


if __name__ == "__main__":
    main()
