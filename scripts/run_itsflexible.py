"""
Phase 2 Step 5: Run ITsFlexible on all Tox-Eval Bench structures.
Prepares the required CSV format from PDB + ANARCI, then calls classify().

Input:  data/tox_eval_bench/tox_eval_bench.json (pdb_id + structure_source)
        data/sabdab/pdb_files/ (local PDB cache)
Output: data/tox_eval_bench/itsflexible_results.csv
  columns: antibody_name, pdb_id, cdrh3_seq, itsflexible_class, confidence
"""

import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)

import sys, json, tempfile, warnings
import pandas as pd
import numpy as np
from pathlib import Path
from Bio.PDB import PDBParser, PPBuilder

sys.path.insert(0, str(Path(__file__).parent.parent))
from anarci import anarci

warnings.filterwarnings('ignore')

# Patch lightning's torch.load to allow loading ITsFlexible's checkpoint
import lightning_fabric.utilities.cloud_io as _lio
import torch as _torch
_orig_load = _lio._load
def _patched_load(path, map_location=None, weights_only=True):
    try:
        return _orig_load(path, map_location=map_location, weights_only=weights_only)
    except Exception:
        return _torch.load(path, map_location=map_location, weights_only=False)
_lio._load = _patched_load

from ITsFlexible.classify import classify

DATA_DIR = Path(__file__).parent.parent / "data" / "tox_eval_bench"
PDB_DIR  = Path(__file__).parent.parent / "data" / "sabdab" / "pdb_files"

# IMGT CDR-H3: positions 105-117 (inclusive) in IMGT numbering
CDR_H3_START, CDR_H3_END = 105, 117


def extract_fv_and_cdrh3(pdb_path: str, h_chain: str = None, l_chain: str = None):
    """
    Extract VH, VL sequences and CDR-H3 sequence + residue indices from PDB.
    Returns dict: {vh_seq, vl_seq, cdrh3_seq, h_chain, l_chain,
                   cdrh3_resi_start, cdrh3_resi_end} or None on failure.
    """
    parser = PDBParser(QUIET=True)
    ppb = PPBuilder()
    try:
        structure = parser.get_structure(Path(pdb_path).stem, pdb_path)
    except Exception:
        return None

    # Build sequence for each chain
    chain_seqs = {}
    for model in structure:
        for chain in model:
            peps = ppb.build_peptides(chain)
            if not peps:
                continue
            seq = ''.join(str(p.get_sequence()) for p in peps)
            if len(seq) >= 80:
                chain_seqs[chain.id] = seq

    # Find H and L chains via ANARCI if not specified
    vh_seq, vl_seq, h_id, l_id = None, None, None, None
    for cid, seq in chain_seqs.items():
        try:
            num, details, _ = anarci([(cid, seq)], scheme='imgt', output=False)
        except Exception:
            continue
        if not num or not num[0]:
            continue
        chain_type = num[0][0][1]
        if chain_type == 0 and vh_seq is None:   # heavy chain
            vh_seq, h_id = seq, cid
        elif chain_type == 1 and vl_seq is None:  # light chain
            vl_seq, l_id = seq, cid
        if vh_seq and vl_seq:
            break

    if vh_seq is None:
        return None

    # Extract CDR-H3 from IMGT numbering
    try:
        num, _, _ = anarci([(h_id, vh_seq)], scheme='imgt', output=False)
    except Exception:
        return None
    if not num or not num[0]:
        return None

    numbering = num[0][0][0]  # list of ((pos, insert), aa)
    cdrh3_residues = [(pos, aa) for (pos, insert), aa in numbering
                      if CDR_H3_START <= pos <= CDR_H3_END and aa != '-']
    if not cdrh3_residues:
        return None

    cdrh3_seq = ''.join(aa for _, aa in cdrh3_residues)
    # Get actual residue numbers from PDB for resi_start/resi_end
    # (approximate: use IMGT position range directly)
    resi_start = CDR_H3_START
    resi_end   = CDR_H3_END

    fv_seq = vh_seq + '_' + (vl_seq or '')

    return {
        'vh_seq': vh_seq, 'vl_seq': vl_seq or '',
        'fv_seq': fv_seq,
        'cdrh3_seq': cdrh3_seq,
        'h_chain': h_id, 'l_chain': l_id,
        'resi_start': resi_start, 'resi_end': resi_end,
    }


def build_itsflexible_csv(entries: list[dict], tmp_dir: Path) -> Path:
    """Build the ITsFlexible input CSV for a batch of antibody entries."""
    rows = []
    for e in entries:
        rows.append({
            'CDRH3':      e['cdrh3_seq'],
            'Fv':         e['fv_seq'],
            'flexible_multi': '',   # unknown — we're predicting
            'n_pdbs':     1,
            'labels':     '',
            'pdb':        e['pdb_path'],
            'ab_chains':  (e['h_chain'] or '') + (e['l_chain'] or ''),
            'chain':      e['h_chain'] or 'H',
            'resi_start': e['resi_start'],
            'resi_end':   e['resi_end'],
            '_antibody_name': e['antibody_name'],
            '_pdb_id':    e['pdb_id'],
        })
    df = pd.DataFrame(rows)
    csv_path = tmp_dir / 'itsflexible_input.csv'
    df.to_csv(csv_path, index=True)
    return csv_path, df


def run_on_pdb(pdb_path: str, antibody_name: str, pdb_id: str) -> dict | None:
    """Run ITsFlexible on a single PDB, return result dict."""
    info = extract_fv_and_cdrh3(pdb_path)
    if info is None:
        return None
    info.update({'pdb_path': pdb_path, 'antibody_name': antibody_name, 'pdb_id': pdb_id})

    with tempfile.TemporaryDirectory() as tmp:
        csv_path, input_df = build_itsflexible_csv([info], Path(tmp))
        out_path = Path(tmp) / 'result.csv'
        try:
            classify(infile=str(csv_path), outfile=str(out_path),
                     predictor='loop', accelerator='cpu')
            result_df = pd.read_csv(out_path)
            if result_df.empty:
                return None
            row = result_df.iloc[0]
            # 'preds' is the continuous flexibility score (0=rigid, 1=flexible)
            flex_score = float(row['preds']) if 'preds' in result_df.columns else None
            return {
                'antibody_name': antibody_name,
                'pdb_id': pdb_id,
                'cdrh3_seq': info['cdrh3_seq'],
                'itsflexible_score': flex_score,
            }
        except Exception as e:
            return {'antibody_name': antibody_name, 'pdb_id': pdb_id,
                    'cdrh3_seq': info.get('cdrh3_seq', ''), 'error': str(e)[:100]}


def main():
    bench = json.loads((DATA_DIR / "tox_eval_bench.json").read_text())
    crystal_entries = [e for e in bench if e['structure_source'] == 'crystal' and e['pdb_id']]
    print(f"Running ITsFlexible on {len(crystal_entries)} crystal structures ...")

    results = []
    for i, entry in enumerate(crystal_entries):
        pdb_path = PDB_DIR / f"{entry['pdb_id'].lower()}.pdb"
        if not pdb_path.exists():
            print(f"  [{i+1}] {entry['antibody_name']}: PDB {entry['pdb_id']} not in cache")
            continue
        print(f"  [{i+1}/{len(crystal_entries)}] {entry['antibody_name']} ({entry['pdb_id']}) ... ", end='', flush=True)
        r = run_on_pdb(str(pdb_path), entry['antibody_name'], entry['pdb_id'])
        if r is None:
            print("FAILED (no CDRH3 found)")
        elif 'error' in r:
            print(f"ERROR: {r['error']}")
            results.append(r)
        else:
            print(f"OK — CDRH3={r['cdrh3_seq']}")
            results.append(r)

    if results:
        df = pd.DataFrame(results)
        out = DATA_DIR / "itsflexible_results.csv"
        df.to_csv(out, index=False)
        print(f"\nSaved {len(results)} results to {out}")
        cols = [c for c in ['antibody_name', 'pdb_id', 'cdrh3_seq', 'itsflexible_score'] if c in df.columns]
        print(df[cols].to_string())
    else:
        print("No results.")


if __name__ == "__main__":
    # Smoke test on atezolizumab (5XXY) first
    print("=== Smoke test: 5XXY (atezolizumab) ===")
    r = run_on_pdb(str(PDB_DIR / '5xxy.pdb'), 'atezolizumab', '5xxy')
    if r and 'error' not in r:
        print(f"CDR-H3: {r.get('cdrh3_seq')}  score={r.get('itsflexible_score')}")
        print("Smoke test PASSED\n")
    else:
        print(f"Smoke test FAILED: {r}")
        sys.exit(1)

    # Full bench run
    main()
