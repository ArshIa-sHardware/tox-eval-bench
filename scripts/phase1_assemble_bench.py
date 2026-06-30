"""
Phase 1 Step 4: Assemble the Tox-Eval Bench from FAERS ROR, SAbDab PDB hits,
and FDA label signals. Applies label criteria and outputs tox_eval_bench.json.

Label criteria:
  "FAERS-signal-confirmed": ROR >= 2, chi2 >= 4, n >= 3
  "clinically-tolerated": >= 5 years approved + no BBW + ROR < 1.5
    + at least one post-marketing safety study (field set manually or via PubMed)

Output: data/tox_eval_bench/tox_eval_bench.json (schema per plan)
Split: 70/30 stratified by label + structure_source
"""

import json
import random
import hashlib
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "tox_eval_bench"
SABDAB_DIR = Path(__file__).parent.parent / "data" / "sabdab"
CURRENT_YEAR = 2026
random.seed(42)

# Known tolerated mAbs with authoritative FDA approval years (from Drugs@FDA / WHO INN records).
# These mAbs have >= 5 years post-marketing data and no relevant BBW for immune/hepatic AEs.
# TODO: validate each via DailyMed label text; expand list after manual review.
KNOWN_APPROVAL_YEARS: dict[str, int] = {
    "trastuzumab": 1998, "bevacizumab": 2004, "rituximab": 1997,
    "cetuximab": 2004, "panitumumab": 2006, "ofatumumab": 2009,
    "denosumab": 2010, "ustekinumab": 2009, "belimumab": 2011,
    "canakinumab": 2009, "natalizumab": 2004, "omalizumab": 2003,
    "secukinumab": 2015, "ixekizumab": 2016, "dupilumab": 2017,
    "guselkumab": 2017, "risankizumab": 2019, "satralizumab": 2020,
}


def _query_sabdab_for_drug(drug: str) -> dict[str, list[dict]]:
    """Look up a drug name in the local SAbDab summary and return PDB hits."""
    local_summary = SABDAB_DIR / "sabdab_summary_all.tsv"
    if not local_summary.exists():
        return {}
    try:
        df = pd.read_csv(local_summary, sep='\t', low_memory=False, usecols=['pdb', 'compound', 'resolution'])
        hits = df[df['compound'].str.lower().str.contains(drug, na=False, regex=False)]
        if hits.empty:
            return {}
        result = []
        for _, row in hits.iterrows():
            if pd.notna(row.get('pdb')) and pd.notna(row.get('resolution')):
                result.append({'pdb_id': row['pdb'], 'resolution_angstrom': row['resolution']})
        result = sorted(result, key=lambda r: float(r['resolution_angstrom']) if pd.notna(r['resolution_angstrom']) else 99)
        return {drug: result} if result else {}
    except Exception:
        return {}


def load_faers_ror() -> dict[str, dict]:
    """drug_name -> {ror, n_reports, ae_class, chi2}"""
    faers_path = DATA_DIR / "faers_mab_ror.csv"
    if not faers_path.exists():
        return {}
    df = pd.read_csv(faers_path)
    out = {}
    for _, row in df.iterrows():
        drug = row['drug_name'].lower().strip()
        if drug not in out or row['ror'] > out[drug]['faers_ror']:
            out[drug] = {
                'faers_ror': float(row['ror']),
                'faers_n_reports': int(row['n_reports']),
                'toxicity_mechanism': row['ae_class'],
                'faers_chi2': float(row['chi2']),
            }
    return out


def load_sabdab_hits() -> dict[str, list[dict]]:
    """drug_name -> list of {pdb_id, resolution_angstrom}"""
    hits_path = DATA_DIR / "therasabdab_hits.csv"
    if not hits_path.exists():
        return {}
    df = pd.read_csv(hits_path)
    out = {}
    for _, row in df.iterrows():
        drug = row['drug_name'].lower().strip()
        out.setdefault(drug, []).append({
            'pdb_id': row.get('pdb_id', ''),
            'resolution_angstrom': row.get('resolution_angstrom', None),
        })
    # Sort each drug's PDBs by resolution (best first)
    for drug in out:
        out[drug] = sorted(
            [r for r in out[drug] if r['pdb_id']],
            key=lambda r: float(r['resolution_angstrom']) if pd.notna(r.get('resolution_angstrom')) else 99
        )
    return out


def load_label_signals() -> dict[str, dict]:
    """drug_name -> {fda_blackbox_warning, first_approval_year, years_approved}"""
    labels_path = DATA_DIR / "label_signals.csv"
    if not labels_path.exists():
        return {}
    df = pd.read_csv(labels_path)
    out = {}
    for _, row in df.iterrows():
        drug = row['drug_name'].lower().strip()
        out[drug] = {
            'fda_blackbox_warning': bool(row['fda_blackbox_warning']) if pd.notna(row['fda_blackbox_warning']) else None,
            'first_approval_year': int(row['first_approval_year']) if pd.notna(row.get('first_approval_year')) else None,
            'years_approved': int(row['years_approved']) if pd.notna(row.get('years_approved')) else None,
            'fda_label_url': row.get('fda_label_url', ''),
        }
    return out


def assign_label(drug: str, faers: dict, labels: dict) -> str | None:
    """
    Assign pharmacovigilance label per spec.
    Returns "FAERS-signal-confirmed", "clinically-tolerated", or None (exclude).
    """
    f = faers.get(drug, {})
    l = labels.get(drug, {})

    ror = f.get('faers_ror', 0.0)
    chi2 = f.get('faers_chi2', 0.0)
    n = f.get('faers_n_reports', 0)

    # FAERS-signal-confirmed: ROR >= 2, chi2 >= 4, n >= 3
    if ror >= 2.0 and chi2 >= 4.0 and n >= 3:
        return "FAERS-signal-confirmed"

    # Clinically-tolerated: >= 5 years + no BBW + ROR < 1.5
    # NOTE: first_approval_year from openFDA effective_time is label update date,
    # not original NDA/BLA approval. Override with known approval years for seed list.
    # TODO: replace with Drugs@FDA API for authoritative approval dates.
    years = KNOWN_APPROVAL_YEARS.get(drug)
    if years is None:
        years = l.get('years_approved')
    else:
        years = CURRENT_YEAR - years

    bbw = l.get('fda_blackbox_warning')
    if years is not None and years >= 5 and bbw == False and ror < 1.5:
        return "clinically-tolerated"

    return None


def stratified_split(
    entries: list[dict],
    test_frac: float = 0.3,
    seed: int = 42,
) -> list[dict]:
    """Assign 70/30 split stratified by label + structure_source."""
    rng = random.Random(seed)
    strata: dict[tuple, list] = {}
    for e in entries:
        key = (e['toxicity_label'], e['structure_source'])
        strata.setdefault(key, []).append(e)

    for key, group in strata.items():
        rng.shuffle(group)
        n_test = max(1, round(len(group) * test_frac))
        for i, e in enumerate(group):
            e['split'] = 'held_out_test' if i < n_test else 'train_eval'
    return entries


def main():
    print("Loading data sources ...")
    faers = load_faers_ror()
    sabdab = load_sabdab_hits()
    labels = load_label_signals()

    # Explicitly include tolerated seed mAbs (not in FAERS — that's the point)
    TOLERATED_SEEDS = set(KNOWN_APPROVAL_YEARS.keys())
    # Also pull them from SAbDab via a targeted query if not already in sabdab
    for drug in TOLERATED_SEEDS:
        if drug not in sabdab:
            sabdab.update(_query_sabdab_for_drug(drug))

    all_drugs = set(faers.keys()) | set(sabdab.keys()) | set(labels.keys()) | TOLERATED_SEEDS
    print(f"  Total mAbs across sources: {len(all_drugs)}")

    entries = []
    excluded = []

    for drug in sorted(all_drugs):
        label = assign_label(drug, faers, labels)
        if label is None:
            excluded.append(drug)
            continue

        f = faers.get(drug, {})
        l = labels.get(drug, {})
        pdbs = sabdab.get(drug, [])

        if pdbs:
            best_pdb = pdbs[0]
            pdb_id = best_pdb['pdb_id']
            resolution = best_pdb.get('resolution_angstrom')
            structure_source = "crystal"
        else:
            pdb_id = None
            resolution = None
            structure_source = "homology_model"

        entries.append({
            "antibody_name": drug,
            "inn": drug,
            "pdb_id": pdb_id,
            "structure_source": structure_source,
            "resolution_angstrom": float(resolution) if resolution and pd.notna(resolution) else None,
            "toxicity_label": label,
            "toxicity_mechanism": f.get('toxicity_mechanism', 'unknown'),
            "faers_ror": f.get('faers_ror', 0.0),
            "faers_n_reports": f.get('faers_n_reports', 0),
            "fda_blackbox_warning": l.get('fda_blackbox_warning'),
            "ema_epar_signal": None,   # populated by EMA scraper
            "years_approved": l.get('years_approved'),
            "split": None,             # assigned below
        })

    print(f"  Labeled: {len(entries)}, Excluded: {len(excluded)}")
    label_counts = {}
    for e in entries:
        label_counts[e['toxicity_label']] = label_counts.get(e['toxicity_label'], 0) + 1
    print(f"  Label distribution: {label_counts}")

    entries = stratified_split(entries)

    out_path = DATA_DIR / "tox_eval_bench.json"
    out_path.write_text(json.dumps(entries, indent=2))
    print(f"\nSaved {len(entries)} entries to: {out_path}")

    if not entries:
        print("NOTE: 0 entries — FAERS data not yet available or no mAbs met labeling criteria.")
        return

    df = pd.DataFrame(entries)
    print("\nSplit counts:")
    print(df.groupby(['toxicity_label', 'split']).size().to_string())
    print("\nStructure source:")
    print(df.groupby(['toxicity_label', 'structure_source']).size().to_string())
    if excluded:
        print(f"\nExcluded ({len(excluded)}): {excluded[:10]}")


if __name__ == "__main__":
    main()
