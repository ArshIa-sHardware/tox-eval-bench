"""
Deterministic validation of the safety-screening pipeline (no API key needed).

For every benchmark antibody, compute the REAL polyreactivity risk score
(the same signal the LLM toxicologist agent reasons over), then validate the
risk score against the held-out FAERS toxicity label.

This establishes the SIGNAL CEILING of the agent framework: the LLM agents add
reasoning/explanation/mutation logic, but their discriminative ceiling is set by
the underlying feature. Reported honestly with class-confound stratification.
"""
import os, sys, json, re, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('PATH',
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', ''))
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "tox_eval_bench"
sys.path.insert(0, str(ROOT / "src" / "agents"))
sys.path.insert(0, str(ROOT / "scripts"))
from real_scoring import developability_features, polyreactivity_risk

CHECKPOINT = ['pd-1','pd-l1','pdcd1','ctla-4','ctla4','lag-3','lag3','tigit','programmed','cd279','cd152']


def main():
    bench = json.load(open(DATA / "tox_eval_bench_v2.json"))
    tsab = pd.read_csv(ROOT / "data" / "sabdab" / "therasabdab_full.csv")
    tsab['t'] = tsab['Therapeutic'].astype(str).str.lower()
    tmap = dict(zip(tsab['t'], tsab['Target'].astype(str)))

    def is_io(name):
        s = (tmap.get(name.lower(),'') + ' ' + tmap.get(re.sub(r'-[a-z]{3,4}$','',name.lower()),'')).lower()
        return any(k in s for k in CHECKPOINT)

    rows = []
    for e in bench:
        name = e['antibody_name']
        risk = polyreactivity_risk(name)
        if "error" in risk:
            continue
        rows.append({
            'name': name,
            'label': e['toxicity_label'],
            'y': 1 if e['toxicity_label']=='FAERS-signal-confirmed' else 0,
            'risk': risk['stickiness_score'],
            'arom_pct': risk['aromatic_percentile'],
            'io': is_io(name),
        })
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "pipeline_validation.csv", index=False)

    from sklearn.metrics import roc_auc_score, accuracy_score
    from scipy.stats import mannwhitneyu
    print(f"Pipeline scored {len(df)} antibodies "
          f"({df.y.sum()} confirmed, {(df.y==0).sum()} tolerated)\n")

    def report(sub, title):
        if sub['y'].nunique() < 2 or len(sub) < 6:
            print(f"{title}: insufficient (n={len(sub)})"); return
        auc = roc_auc_score(sub['y'], sub['risk'])
        # decision rule: top-tertile risk -> predict toxic
        thr = sub['risk'].quantile(0.5)
        pred = (sub['risk'] >= thr).astype(int)
        acc = accuracy_score(sub['y'], pred)
        print(f"{title}: n={len(sub)}  AUC={auc:.3f}  (median-threshold acc={acc:.2f})")

    print("=== Pipeline risk score vs FAERS toxicity label ===")
    report(df, "  ALL antibodies (uncontrolled)")
    report(df[~df.io], "  NON-immuno-oncology (class-controlled)")
    print()
    print(f"  immuno-oncology in confirmed: {df[(df.y==1)].io.sum()}/{(df.y==1).sum()}")
    print(f"  immuno-oncology in tolerated: {df[(df.y==0)].io.sum()}/{(df.y==0).sum()}")
    print()
    print("INTERPRETATION: uncontrolled AUC reflects the class-confounded signal;")
    print("class-controlled AUC is the honest discriminative ceiling of the pipeline.")


if __name__ == "__main__":
    main()
