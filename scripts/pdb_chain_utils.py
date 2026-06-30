"""
PDB Chain Detection Utility
============================
Shared module used by all Tox-Eval Bench analysis scripts.

Provides:
  classify_chains(pdb_path)  →  dict with keys:
    'VH': chain_id or None
    'VL': chain_id or None
    'antigen': list of chain_ids
    'nanobody': bool
    'warnings': list of strings

  get_cdr_residues(pdb_path, chain_id, chain_type)  →  set of res_ids
    Uses ANARCI IMGT numbering on the actual PDB sequence.
    chain_type: 'H' or 'L'

  extract_chain_seq(pdb_path, chain_id)  →  (seq_str, res_id_list)
    Extracts one-letter sequence and corresponding PDB residue IDs from ATOM records.

Special cases handled:
  - Non H/L chain naming (A/B/C/D etc.)
  - Swapped labels (avelumab 4nki: H=light, L=heavy)
  - Crystallographic dimers (erenumab 6umh: H/L/h/l — uses uppercase copy)
  - Nanobodies (caplacizumab 7a6o: VHH only, no light chain)
  - Multi-antibody structures (odesivimab 7tn9: use first VH/VL pair found)
  - Antigen chains identified by ANARCI failure + residue count ≥ 30
"""
import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
import numpy as np
from pathlib import Path

THREE_TO_ONE = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
    "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
    "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
}

# IMGT CDR positions for VH and VL
IMGT_CDR_H = [(27, 38), (56, 65), (105, 117)]
IMGT_CDR_L = [(27, 38), (56, 65), (105, 117)]


def extract_chain_seq(pdb_path, chain_id):
    """
    Extract (sequence, res_id_list) from ATOM records for a single chain.
    Returns only amino acid residues. Each position in seq corresponds to
    the PDB residue ID in res_id_list.
    """
    seen = {}  # res_id -> (res_name, insertion_code)
    order = []
    with open(pdb_path) as f:
        for line in f:
            if line[:4] != 'ATOM':
                continue
            if line[21] != chain_id:
                continue
            try:
                res_id = int(line[22:26].strip())
                ins_code = line[26].strip()
                res_name = line[17:20].strip()
            except (ValueError, IndexError):
                continue
            key = (res_id, ins_code)
            if key not in seen:
                seen[key] = res_name
                order.append(key)

    seq = ''
    res_ids = []
    for key in order:
        aa = THREE_TO_ONE.get(seen[key])
        if aa is None:
            continue
        seq += aa
        res_ids.append(key[0])  # use numeric part only

    return seq, res_ids


def _anarci_classify(seq):
    """
    Run ANARCI on a sequence.
    Returns (chain_type, imgt_numbering) where:
      chain_type: 'H', 'K', 'L', or None (not an antibody chain)
      imgt_numbering: list of (imgt_pos, aa) for positions that are not gaps
    """
    try:
        from anarci import anarci as run_anarci
        result, _, details = run_anarci(
            [('q', seq)], scheme='imgt', output=False
        )
    except Exception:
        return None, [], None

    if not result or not result[0]:
        return None, [], None

    # details[i] = [header_row, hit1, hit2, ...]
    # header_row = ['id', 'description', 'evalue', ...]
    # hit1 = ['human_H', '', evalue, bitscore, ...]
    try:
        best_hit = details[0][1][0]  # e.g. 'human_H' — index 1 skips header
        chain_type = best_hit.split('_')[-1]  # 'H', 'K', or 'L'
        if chain_type not in ('H', 'K', 'L'):
            chain_type = None
    except (IndexError, TypeError):
        chain_type = None

    # IMGT numbering: list of (imgt_pos_int, aa) for non-gap positions only
    # result[0] is a list of domain hits; take first hit's numbering
    numbering_raw = result[0][0][0]
    imgt_numbering = [
        (pos[0], aa) for pos, aa in numbering_raw if aa != '-'
    ]

    return chain_type, imgt_numbering, details


def classify_chains(pdb_path):
    """
    Classify all chains in a PDB as VH, VL, or antigen using ANARCI.

    Returns dict:
      {
        'VH': chain_id,          # first heavy chain found, None if missing
        'VL': chain_id,          # first light chain found (K or L), None if missing
        'VH_type': 'H'|None,
        'VL_type': 'K'|'L'|None,
        'antigen': [chain_ids],  # chains ANARCI could not classify as Ab
        'nanobody': bool,        # True if VH present but VL absent AND chain < 150 residues
        'all_VH': [chain_ids],   # all heavy chains (for dimers)
        'all_VL': [chain_ids],
        'warnings': [str],
      }
    """
    pdb_path = str(pdb_path)
    warnings = []

    # Collect all chains present
    chain_ids = set()
    with open(pdb_path) as f:
        for line in f:
            if line[:4] == 'ATOM':
                chain_ids.add(line[21])

    # Sort: uppercase H/L first (conventional naming), then others
    def chain_sort_key(c):
        priority = {'H': 0, 'L': 1}
        return (priority.get(c, 2), c)

    chain_ids = sorted(chain_ids, key=chain_sort_key)

    VH_chains = []
    VL_chains = []
    antigen_chains = []

    for cid in chain_ids:
        seq, res_ids = extract_chain_seq(pdb_path, cid)
        if len(seq) < 30:
            # Too short to be antibody or meaningful antigen
            continue

        chain_type, imgt_num, _ = _anarci_classify(seq)

        if chain_type == 'H':
            VH_chains.append(cid)
        elif chain_type in ('K', 'L'):
            VL_chains.append(cid)
        else:
            if len(seq) >= 30:
                antigen_chains.append(cid)

    # Nanobody detection: VH present, VL absent, VH sequence is short (VHH ~120 aa)
    nanobody = False
    if VH_chains and not VL_chains:
        seq, _ = extract_chain_seq(pdb_path, VH_chains[0])
        if len(seq) <= 150:
            nanobody = True
            warnings.append(f"Nanobody detected (VHH only, chain {VH_chains[0]}, len={len(seq)})")

    # Warn on dimers
    if len(VH_chains) > 1:
        warnings.append(f"Multiple VH chains found: {VH_chains} — using first ({VH_chains[0]})")
    if len(VL_chains) > 1:
        warnings.append(f"Multiple VL chains found: {VL_chains} — using first ({VL_chains[0]})")

    if not VH_chains:
        warnings.append("No VH chain found by ANARCI")
    if not VL_chains and not nanobody:
        warnings.append("No VL chain found by ANARCI")

    return {
        'VH':       VH_chains[0] if VH_chains else None,
        'VL':       VL_chains[0] if VL_chains else None,
        'VH_type':  'H' if VH_chains else None,
        'VL_type':  None,  # could distinguish K vs L if needed
        'antigen':  antigen_chains,
        'nanobody': nanobody,
        'all_VH':   VH_chains,
        'all_VL':   VL_chains,
        'warnings': warnings,
    }


def get_cdr_residues(pdb_path, chain_id, chain_type):
    """
    Get the set of PDB residue IDs that correspond to CDR positions
    for the given chain, using ANARCI IMGT numbering mapped back to
    actual PDB residue IDs.

    chain_type: 'H' or 'L' (determines CDR IMGT ranges)
    Returns: set of integer PDB residue IDs, or empty set on failure.
    Also returns the full IMGT->PDB_resid mapping for framework analysis.
    """
    seq, res_ids = extract_chain_seq(pdb_path, chain_id)
    if not seq:
        return set(), {}

    # Run ANARCI once, use results for both classification and numbering
    from anarci import anarci as run_anarci
    anarci_result, _, anarci_details = run_anarci(
        [('q', seq)], scheme='imgt', output=False
    )
    if not anarci_result or not anarci_result[0]:
        return set(), {}

    # Determine query_start offset (where in seq the Fv alignment begins)
    try:
        query_start = anarci_details[0][1][5]  # 0-based index into seq
    except (IndexError, TypeError):
        query_start = 0

    # Build IMGT->PDB residue ID map by walking alignment with gaps
    numbering_with_gaps = anarci_result[0][0][0]
    imgt_to_pdb = {}
    seq_pos = query_start
    for (imgt_pos, ins), aa in numbering_with_gaps:
        if aa == '-':
            continue  # insertion in reference — query position does not advance
        if seq_pos < len(res_ids):
            imgt_to_pdb[imgt_pos] = res_ids[seq_pos]
        seq_pos += 1

    cdr_ranges = IMGT_CDR_H if chain_type == 'H' else IMGT_CDR_L
    cdr_pdb_res = set()
    for imgt_pos, pdb_resid in imgt_to_pdb.items():
        if any(lo <= imgt_pos <= hi for lo, hi in cdr_ranges):
            cdr_pdb_res.add(pdb_resid)

    return cdr_pdb_res, imgt_to_pdb


def get_framework_residues(pdb_path, chain_id, chain_type):
    """Return PDB residue IDs for framework (non-CDR) positions."""
    cdr_res, imgt_to_pdb = get_cdr_residues(pdb_path, chain_id, chain_type)
    all_res = set(imgt_to_pdb.values())
    return all_res - cdr_res, imgt_to_pdb


# Quick smoke test
if __name__ == '__main__':
    import sys
    pdb = sys.argv[1] if len(sys.argv) > 1 else 'data/sabdab/pdb_files/6cr1.pdb'
    print(f"Testing: {pdb}")
    result = classify_chains(pdb)
    print(f"  VH chain: {result['VH']}  VL chain: {result['VL']}")
    print(f"  Antigen:  {result['antigen']}")
    print(f"  Nanobody: {result['nanobody']}")
    print(f"  Warnings: {result['warnings']}")
    if result['VH']:
        cdr, imap = get_cdr_residues(pdb, result['VH'], 'H')
        print(f"  VH CDR residues (n={len(cdr)}): {sorted(cdr)[:10]}...")
    if result['VL']:
        cdr, imap = get_cdr_residues(pdb, result['VL'], 'L')
        print(f"  VL CDR residues (n={len(cdr)}): {sorted(cdr)[:10]}...")
