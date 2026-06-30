"""
(1) Validate predicted structures recover the crystal aromaticity signal.
(2) Expanded confirmatory test on uniform predicted structures (n=57 vs 33).
(3) Target-class confound check: does aromaticity track toxicity or just drug class?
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
PRED = ROOT / "data" / "predicted_structures"
CRYS = ROOT / "data" / "sabdab" / "pdb_files"
sys.path.insert(0, str(ROOT / "scripts"))
from cdr_structural_patches import features_for_structure


def safe(n): return re.sub(r'[^a-z0-9]+', '_', n.lower())


def aromatic_for(pdb_path):
    try:
        f = features_for_structure(str(pdb_path))
        return f['exp_aromatic_frac'] if f else None
    except Exception:
        return None


def main():
    seqs = pd.read_csv(DATA / "bench_sequences.csv")
    bench = json.load(open(DATA / "tox_eval_bench.json"))
    pdb_map = {e['antibody_name']: e.get('pdb_id') for e in bench}
    tsab = pd.read_csv(ROOT / "data" / "sabdab" / "therasabdab_full.csv")
    tsab['t'] = tsab['Therapeutic'].astype(str).str.lower()
    target_map = dict(zip(tsab['t'], tsab['Target'].astype(str)))

    # Compute aromaticity on predicted structures
    rows = []
    for _, r in seqs.iterrows():
        p = PRED / f"{safe(r['antibody_name'])}.pdb"
        if not p.exists():
            continue
        a = aromatic_for(p)
        if a is None:
            continue
        rows.append({'name': r['antibody_name'], 'label': r['label'],
                     'arom_pred': a})
    df = pd.DataFrame(rows)

    # ---- (1) VALIDATION: predicted vs crystal on overlap ----
    print("="*60)
    print("(1) VALIDATION: predicted vs crystal aromaticity agreement")
    print("="*60)
    pairs = []
    for _, r in df.iterrows():
        pdb = pdb_map.get(r['name'])
        if pdb:
            cp = CRYS / f"{str(pdb).lower()}.pdb"
            if cp.exists():
                ac = aromatic_for(cp)
                if ac is not None:
                    pairs.append((r['arom_pred'], ac))
    if len(pairs) >= 5:
        pa = np.array(pairs)
        from scipy.stats import pearsonr
        rr, pp = pearsonr(pa[:,0], pa[:,1])
        print(f"  n overlap = {len(pairs)}")
        print(f"  Pearson r (pred vs crystal) = {rr:.3f} (p={pp:.4f})")
        print(f"  {'ROBUST (r>0.6): mixing/predicting justified' if rr>0.6 else 'WEAK: predicted structures lose the signal'}")

    # ---- (2) EXPANDED TEST on predicted structures ----
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    c = df[df.label=='confirmed']['arom_pred'].values
    t = df[df.label=='tolerated']['arom_pred'].values
    y = np.r_[np.ones(len(c)), np.zeros(len(t))]; v = np.r_[c,t]
    u,p = mannwhitneyu(c,t,alternative='greater')
    auc = roc_auc_score(y,v)
    rng = np.random.RandomState(0); aucs=[]
    for _ in range(5000):
        idx=rng.choice(len(y),len(y),replace=True)
        if len(np.unique(y[idx]))<2: continue
        aucs.append(roc_auc_score(y[idx],v[idx]))
    lo,hi=np.percentile(aucs,[2.5,97.5])
    print("\n"+"="*60)
    print(f"(2) EXPANDED TEST on predicted structures (n={len(c)} conf, {len(t)} tol)")
    print("="*60)
    print(f"  confirmed median={np.median(c):.4f}  tolerated median={np.median(t):.4f}")
    print(f"  AUC={auc:.3f}  95% CI [{lo:.3f},{hi:.3f}]  p={p:.4f}")

    # ---- (3) TARGET-CLASS CONFOUND ----
    print("\n"+"="*60)
    print("(3) CONFOUND: does aromaticity track toxicity or drug class?")
    print("="*60)
    CHECKPOINT = ['pd-1','pd-l1','pdcd1','ctla-4','ctla4','lag-3','lag3','tigit','programmed']
    def is_io(name):
        tgt = target_map.get(name.lower(), '').lower()
        tgt2 = target_map.get(re.sub(r'-[a-z]{3,4}$','',name.lower()), '').lower()
        s = tgt + ' ' + tgt2
        return any(k in s for k in CHECKPOINT)
    df['io'] = df['name'].apply(is_io)
    print(f"  Immuno-oncology (checkpoint) antibodies: {df['io'].sum()}/{len(df)}")
    print(f"    among confirmed: {df[(df.label=='confirmed')]['io'].sum()}/{(df.label=='confirmed').sum()}")
    print(f"    among tolerated: {df[(df.label=='tolerated')]['io'].sum()}/{(df.label=='tolerated').sum()}")
    # Does aromaticity separate IO from non-IO? (if yes, it's a class marker)
    io_a = df[df.io]['arom_pred'].values; nio_a = df[~df.io]['arom_pred'].values
    if len(io_a)>=3 and len(nio_a)>=3:
        yy=np.r_[np.ones(len(io_a)),np.zeros(len(nio_a))]
        auc_io=roc_auc_score(yy,np.r_[io_a,nio_a])
        print(f"  AUC(aromaticity predicts IO-class) = {auc_io:.3f}")
        print(f"    -> if ~0.5, aromaticity is NOT a class marker (good)")
        print(f"    -> if high, the toxicity signal may be confounded by class")
    # Key test: within NON-IO antibodies, does aromaticity still separate tox/tol?
    sub = df[~df.io]
    cc = sub[sub.label=='confirmed']['arom_pred'].values
    tt = sub[sub.label=='tolerated']['arom_pred'].values
    if len(cc)>=3 and len(tt)>=3:
        u2,p2 = mannwhitneyu(cc,tt,alternative='greater')
        a2 = roc_auc_score(np.r_[np.ones(len(cc)),np.zeros(len(tt))], np.r_[cc,tt])
        print(f"\n  WITHIN non-IO antibodies (controls for class):")
        print(f"    confirmed n={len(cc)}, tolerated n={len(tt)}")
        print(f"    AUC={a2:.3f}  p={p2:.4f}")
        print(f"    {'SURVIVES class control - signal is NOT just drug class' if p2<0.10 else 'WEAKENS under class control - partly confounded'}")

    df.to_csv(DATA / "predicted_aromaticity.csv", index=False)


if __name__ == "__main__":
    main()
