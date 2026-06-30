"""
CONFIRMATORY TEST of the pre-registered hypothesis (PREREGISTRATION_aromaticity.md).

Primary hypothesis: surface-exposed CDR aromatic fraction (exp_aromatic_frac) is
HIGHER in FAERS-signal-confirmed than clinically-tolerated mAbs.
Test: one-sided Mann-Whitney U (confirmed > tolerated), alpha=0.05.
Success: p < 0.05 AND bootstrap-AUC 95% CI lower bound > 0.5.

Runs ONCE on the expanded benchmark. No metric variants, no post-hoc selection.
"""
import os
os.environ['PATH'] = (
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', '')
)
import sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "tox_eval_bench"
PDB_DIR = ROOT / "data" / "sabdab" / "pdb_files"
sys.path.insert(0, str(ROOT / "scripts"))
from cdr_structural_patches import features_for_structure


def collect(name_pdb_label):
    rows = []
    for name, pdb, label in name_pdb_label:
        p = PDB_DIR / f"{pdb.lower()}.pdb"
        if not p.exists():
            continue
        try:
            f = features_for_structure(str(p))
        except Exception:
            f = None
        if f is None:
            continue
        f.update({'name': name, 'pdb': pdb, 'label': label})
        rows.append(f)
    return rows


def main():
    bench = json.load(open(DATA / "tox_eval_bench.json"))
    flex = pd.read_csv(DATA / "itsflexible_results.csv")

    # Confirmed: crystal structures from existing bench (FAERS-signal-confirmed)
    confirmed = []
    for n in flex['antibody_name']:
        e = next((b for b in bench if b['antibody_name'] == n), None)
        if e and e['toxicity_label'] == 'FAERS-signal-confirmed' and e.get('pdb_id'):
            confirmed.append((n, e['pdb_id'], 'confirmed'))

    # Tolerated: 4 original clean + expanded set (already axis-filtered)
    tol = [('bevacizumab','7v5n','tolerated'),('canakinumab','4g5z','tolerated'),
           ('panitumumab','5sx5','tolerated'),('natalizumab','6fg1','tolerated')]
    exp = pd.read_csv(DATA / "tolerated_expanded.csv")
    for _, r in exp.iterrows():
        tol.append((r['antibody_name'], r['pdb_id'], 'tolerated'))
    # dedupe by name
    seen=set(); tol2=[]
    for t in tol:
        if t[0] not in seen:
            seen.add(t[0]); tol2.append(t)

    print(f"Computing structural patches: {len(confirmed)} confirmed, {len(tol2)} tolerated ...")
    rows = collect(confirmed) + collect(tol2)
    df = pd.DataFrame(rows).drop_duplicates(subset='name')
    df.to_csv(DATA / "confirmatory_features.csv", index=False)
    nc = (df.label=='confirmed').sum(); nt = (df.label=='tolerated').sum()
    print(f"Final: {nc} confirmed, {nt} tolerated\n")

    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    c = df[df.label=='confirmed']['exp_aromatic_frac'].values
    t = df[df.label=='tolerated']['exp_aromatic_frac'].values
    y = np.r_[np.ones(len(c)), np.zeros(len(t))]
    vals = np.r_[c, t]

    # PRE-REGISTERED PRIMARY TEST
    u, p = mannwhitneyu(c, t, alternative='greater')
    auc = roc_auc_score(y, vals)
    rng = np.random.RandomState(0)
    aucs = []
    for _ in range(5000):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2: continue
        aucs.append(roc_auc_score(y[idx], vals[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])

    print("="*60)
    print("PRE-REGISTERED CONFIRMATORY RESULT — exp_aromatic_frac")
    print("="*60)
    print(f"  confirmed median = {np.median(c):.4f}  (n={len(c)})")
    print(f"  tolerated median = {np.median(t):.4f}  (n={len(t)})")
    print(f"  ROC-AUC          = {auc:.3f}")
    print(f"  bootstrap 95% CI = [{lo:.3f}, {hi:.3f}]")
    print(f"  Mann-Whitney one-sided (confirmed>tol) p = {p:.4f}")
    print()
    success = (p < 0.05) and (lo > 0.5)
    print(f"  SUCCESS CRITERION (p<0.05 AND CI_low>0.5): {'MET ✓' if success else 'NOT MET'}")


if __name__ == "__main__":
    main()
