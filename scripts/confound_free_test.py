"""
Confound-free analyses (decide Direction A vs B):
 (1) Among already-toxic (confirmed) antibodies, does structure predict toxicity
     MECHANISM (hepatotoxicity / immune_related / off_target)? No tox/tol confound.
 (2) Is mechanism just a proxy for checkpoint-inhibitor class? (confound check on the
     confound-free test).
 (3) Within non-immuno-oncology antibodies only: any structural tox/tol signal?
Crystal structures only (predicted structures shown to lose the aromaticity signal).
"""
import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
import sys, json, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "tox_eval_bench"
CRYS = ROOT / "data" / "sabdab" / "pdb_files"
sys.path.insert(0, str(ROOT / "scripts"))
from cdr_structural_patches import features_for_structure

CHECKPOINT = ['pd-1','pd-l1','pdcd1','ctla-4','ctla4','lag-3','lag3','tigit','programmed','cd279','cd152']


def main():
    bench = json.load(open(DATA / "tox_eval_bench.json"))
    tsab = pd.read_csv(ROOT / "data" / "sabdab" / "therasabdab_full.csv")
    tsab['t'] = tsab['Therapeutic'].astype(str).str.lower()
    target_map = dict(zip(tsab['t'], tsab['Target'].astype(str)))

    def is_io(name):
        s = (target_map.get(name.lower(),'') + ' ' +
             target_map.get(re.sub(r'-[a-z]{3,4}$','',name.lower()),'')).lower()
        return any(k in s for k in CHECKPOINT)

    # All confirmed with crystal structures + their mechanism
    rows = []
    for e in bench:
        if e['toxicity_label'] != 'FAERS-signal-confirmed': continue
        if not (e.get('structure_source')=='crystal' and e.get('pdb_id')): continue
        p = CRYS / f"{e['pdb_id'].lower()}.pdb"
        if not p.exists(): continue
        try:
            f = features_for_structure(str(p))
        except Exception:
            f = None
        if not f: continue
        rows.append({'name': e['antibody_name'], 'mech': e.get('toxicity_mechanism','?'),
                     'arom': f['exp_aromatic_frac'], 'hydro': f['exp_hydrophobic_frac'],
                     'pos': f['exp_positive_frac'], 'io': is_io(e['antibody_name'])})
    df = pd.DataFrame(rows)
    print(f"Confirmed w/ crystal structure: {len(df)}")
    print("\nMechanism composition + checkpoint-class overlap:")
    for m, g in df.groupby('mech'):
        print(f"  {m:16s} n={len(g):2d}  checkpoint={g['io'].sum()}/{len(g)}  arom_med={g['arom'].median():.3f}")

    # (1) Does aromaticity differ by mechanism? (Kruskal-Wallis)
    from scipy.stats import kruskal, mannwhitneyu
    groups = [g['arom'].values for _, g in df.groupby('mech') if len(g)>=3]
    if len(groups) >= 2:
        h, p = kruskal(*groups)
        print(f"\n(1) Aromaticity differs by mechanism? Kruskal-Wallis H={h:.2f} p={p:.4f}")

    # (2) Is 'immune_related' just checkpoint class?
    imm = df[df.mech=='immune_related']
    print(f"\n(2) immune_related mechanism: {imm['io'].sum()}/{len(imm)} are checkpoint inhibitors")
    print("    -> if most are checkpoint, mechanism is a class proxy (confounded)")

    # (3) off_target (polyreactivity-driven?) vs immune_related, EXCLUDING checkpoint
    noio = df[~df.io]
    print(f"\n(3) Among NON-checkpoint confirmed (n={len(noio)}):")
    for m, g in noio.groupby('mech'):
        print(f"      {m:16s} n={len(g):2d}  arom_med={g['arom'].median():.3f} hydro_med={g['hydro'].median():.3f}")
    ot = noio[noio.mech=='off_target']['arom'].values
    ir = noio[noio.mech=='immune_related']['arom'].values
    if len(ot)>=3 and len(ir)>=3:
        u,p = mannwhitneyu(ot, ir, alternative='two-sided')
        print(f"    off_target vs immune_related aromaticity (non-checkpoint): p={p:.4f}")


if __name__ == "__main__":
    main()
