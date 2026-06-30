"""
Predict Fv structures for all matched bench antibodies with ImmuneBuilder
(ABodyBuilder2). Resumable: skips antibodies already predicted.
Output: data/predicted_structures/<name>.pdb
"""
import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
import sys, warnings, re
warnings.filterwarnings('ignore')
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent.parent / "data" / "tox_eval_bench"
OUT = Path(__file__).parent.parent / "data" / "predicted_structures"
OUT.mkdir(exist_ok=True)


def safe(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower())


def main():
    df = pd.read_csv(DATA / "bench_sequences.csv")
    from ImmuneBuilder import ABodyBuilder2
    predictor = ABodyBuilder2()
    done = ok = fail = 0
    for _, r in df.iterrows():
        out_pdb = OUT / f"{safe(r['antibody_name'])}.pdb"
        if out_pdb.exists():
            done += 1
            continue
        try:
            ab = predictor.predict({'H': r['H'], 'L': r['L']})
            ab.save(str(out_pdb))
            ok += 1
            print(f"  OK   {r['antibody_name']} ({r['label']})", flush=True)
        except Exception as e:
            fail += 1
            print(f"  FAIL {r['antibody_name']}: {str(e)[:80]}", flush=True)
    print(f"\nDone. predicted now={ok}, already had={done}, failed={fail}")
    print(f"Total predicted structures in {OUT}: {len(list(OUT.glob('*.pdb')))}")


if __name__ == "__main__":
    main()
