"""
Run ANARCI IMGT numbering on all local SAbDab PDB files.
Output: data/sabdab/anarci_imgt_labels.json
  { pdb_id: { "H": {res_idx: region_label}, "L": {res_idx: region_label} } }
Region labels (IMGT): 0=pad,1=FW1,2=CDR1,3=FW2,4=CDR2,5=FW3,6=CDR3,7=FW4
"""

import os, sys, json
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)

from pathlib import Path
from Bio import SeqIO
from Bio.PDB import PDBParser, PPBuilder
from anarci import anarci

PDB_DIR = Path(__file__).parent.parent / "data" / "sabdab" / "pdb_files"
OUT_FILE = Path(__file__).parent.parent / "data" / "sabdab" / "anarci_imgt_labels.json"

# IMGT CDR positions (approximate; exact boundaries per IMGT scheme)
# We assign region based on IMGT position number
def imgt_position_to_region(pos: int) -> int:
    """Map IMGT position number to region label integer."""
    if pos <= 26:      return 1  # FW1
    elif pos <= 38:    return 2  # CDR1
    elif pos <= 55:    return 3  # FW2
    elif pos <= 65:    return 4  # CDR2
    elif pos <= 104:   return 5  # FW3
    elif pos <= 117:   return 6  # CDR3
    else:              return 7  # FW4


def extract_fv_sequences(pdb_path: Path):
    """Extract VH and VL sequences from PDB using PPBuilder."""
    parser = PDBParser(QUIET=True)
    ppb = PPBuilder()
    try:
        structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    except Exception:
        return {}
    
    chains = {}
    for model in structure:
        for chain in model:
            seqs = ppb.build_peptides(chain)
            if not seqs:
                continue
            full_seq = ''.join(str(pp.get_sequence()) for pp in seqs)
            if len(full_seq) >= 80:
                chains[chain.id] = full_seq
    return chains


def number_sequence(seq: str, chain_type: str = None):
    """Run ANARCI on a sequence; return list of (imgt_pos, aa) or None."""
    seqs = [(chain_type or 'H', seq)]
    try:
        numbering, details, _ = anarci(seqs, scheme='imgt', output=False)
    except Exception as e:
        return None
    if not numbering or not numbering[0]:
        return None
    return numbering[0][0][0]  # list of ((pos, insert), aa)


def build_region_map(numbered):
    """Convert ANARCI numbering to {seq_idx: region_label} dict."""
    region_map = {}
    idx = 0
    for (pos, insert), aa in numbered:
        if aa == '-':
            continue
        region = imgt_position_to_region(pos)
        region_map[idx] = region
        idx += 1
    return region_map


def main():
    pdb_files = sorted(PDB_DIR.glob("*.pdb"))
    print(f"Processing {len(pdb_files)} PDB files ...")
    
    results = {}
    failed = []
    
    for i, pdb_path in enumerate(pdb_files):
        pdb_id = pdb_path.stem
        chains = extract_fv_sequences(pdb_path)
        
        entry = {}
        for chain_id, seq in chains.items():
            numbered = number_sequence(seq)
            if numbered is not None:
                entry[chain_id] = build_region_map(numbered)
        
        if entry:
            results[pdb_id] = entry
        else:
            failed.append(pdb_id)
        
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(pdb_files)} done, {len(results)} succeeded, {len(failed)} failed")
    
    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {OUT_FILE}")
    print(f"Succeeded: {len(results)}, Failed: {len(failed)}")
    if failed[:5]:
        print(f"Sample failures: {failed[:5]}")


if __name__ == "__main__":
    main()
