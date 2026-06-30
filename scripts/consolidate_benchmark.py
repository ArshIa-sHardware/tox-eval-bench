"""
Consolidate the Tox-Eval Bench into ONE authoritative file.

Merges: original tox_eval_bench.json (labels, FAERS, BBW) + expanded tolerated
class + matched sequences + crystal/predicted structure availability + computed
features (aromaticity, flexibility). Output a single tox_eval_bench_v2.json and a
flat CSV for analysis.
"""
import os, sys, json, re
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "tox_eval_bench"
CRYS = ROOT / "data" / "sabdab" / "pdb_files"
PRED = ROOT / "data" / "predicted_structures"


def safe(n): return re.sub(r'[^a-z0-9]+', '_', n.lower())


def main():
    orig = json.load(open(DATA / "tox_eval_bench.json"))
    orig_by_name = {e['antibody_name']: e for e in orig}
    seqs = pd.read_csv(DATA / "bench_sequences.csv")
    exp = pd.read_csv(DATA / "tolerated_expanded.csv")
    exp_pdb = dict(zip(exp['antibody_name'], exp['pdb_id']))
    exp_year = dict(zip(exp['antibody_name'], exp['year_recommended']))

    # Computed features (predicted-structure aromaticity) + crystal aromaticity + flexibility
    pred_arom = {}
    if (DATA / "predicted_aromaticity.csv").exists():
        pa = pd.read_csv(DATA / "predicted_aromaticity.csv")
        pred_arom = dict(zip(pa['name'], pa['arom_pred']))
    cryst_arom = {}
    if (DATA / "confirmatory_features.csv").exists():
        cf = pd.read_csv(DATA / "confirmatory_features.csv")
        cryst_arom = dict(zip(cf['name'], cf['exp_aromatic_frac']))
    flex = {}
    if (DATA / "itsflexible_results.csv").exists():
        fl = pd.read_csv(DATA / "itsflexible_results.csv")
        flex = dict(zip(fl['antibody_name'], fl['itsflexible_score']))

    entries = []
    for _, r in seqs.iterrows():
        name = r['antibody_name']
        o = orig_by_name.get(name, {})
        # crystal pdb: original (confirmed) or expansion (tolerated) or original tolerated
        crystal_pdb = o.get('pdb_id') or exp_pdb.get(name)
        has_crystal = bool(crystal_pdb) and (CRYS / f"{str(crystal_pdb).lower()}.pdb").exists()
        pred_path = PRED / f"{safe(name)}.pdb"
        entries.append({
            'antibody_name': name,
            'toxicity_label': 'FAERS-signal-confirmed' if r['label']=='confirmed' else 'clinically-tolerated',
            'toxicity_mechanism': o.get('toxicity_mechanism'),
            'faers_ror': o.get('faers_ror'),
            'faers_n_reports': o.get('faers_n_reports'),
            'crystal_pdb_id': crystal_pdb if has_crystal else None,
            'has_crystal_structure': has_crystal,
            'has_predicted_structure': pred_path.exists(),
            'year_approved': exp_year.get(name) or o.get('years_approved'),
            'cdr_aromaticity_crystal': cryst_arom.get(name),
            'cdr_aromaticity_predicted': pred_arom.get(name),
            'cdr_flexibility_itsflexible': flex.get(name),
        })

    # Write JSON
    out_json = DATA / "tox_eval_bench_v2.json"
    json.dump(entries, open(out_json, 'w'), indent=2, default=str)
    # Write flat CSV
    df = pd.DataFrame(entries)
    df.to_csv(DATA / "tox_eval_bench_v2.csv", index=False)

    print(f"Consolidated benchmark: {len(entries)} antibodies -> {out_json.name}, .csv")
    print(f"\nBy label:")
    print(df['toxicity_label'].value_counts().to_string())
    print(f"\nStructure coverage:")
    print(f"  crystal:   {df['has_crystal_structure'].sum()}")
    print(f"  predicted: {df['has_predicted_structure'].sum()}")
    print(f"\nFeature coverage:")
    print(f"  crystal aromaticity:   {df['cdr_aromaticity_crystal'].notna().sum()}")
    print(f"  predicted aromaticity: {df['cdr_aromaticity_predicted'].notna().sum()}")
    print(f"  ITsFlexible:           {df['cdr_flexibility_itsflexible'].notna().sum()}")
    print(f"\nBy label x crystal structure:")
    print(df.groupby('toxicity_label')['has_crystal_structure'].agg(['sum','count']).to_string())


if __name__ == "__main__":
    main()
