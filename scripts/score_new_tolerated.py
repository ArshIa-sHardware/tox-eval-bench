"""Score the recovered clinically-tolerated structures with ITsFlexible."""
import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
import sys, json, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from run_itsflexible import run_on_pdb, PDB_DIR

NEW = [("dupilumab", "6wg8"), ("ofatumumab", "3giz"), ("belimumab", "5y9k")]


def main():
    out = []
    for name, pdb in NEW:
        r = run_on_pdb(str(PDB_DIR / f"{pdb}.pdb"), name, pdb)
        if r and 'error' not in r:
            print(f"{name:12s} {pdb}: score={r['itsflexible_score']:.4f} CDRH3={r['cdrh3_seq']}")
            out.append(r)
        else:
            print(f"{name:12s} {pdb}: FAILED {r}")
    json.dump(out, open('/tmp/new_tolerated_scores.json', 'w'))


if __name__ == "__main__":
    main()
