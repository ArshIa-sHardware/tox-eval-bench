"""
Real scoring backend for the agent tools — replaces the mock stubs.

Computes genuine, literature-grounded structural risk features from the actual
antibody structure (crystal or predicted) in the consolidated benchmark:
  - developability: TAP-style surface aromatic/hydrophobic/charge fractions
  - polyreactivity risk: aromatic + hydrophobic surface exposure (the mechanism
    that drives off-target/nonspecific binding; Birtalan 2008, Jain 2017)

These are the SAME features the benchmark evaluated. We deliberately do NOT
fabricate Rosetta ΔG or a GTEx RAG we don't have; binding affinity is out of
scope for a toxicity benchmark and is reported as "not computed".
"""
import os, re, json, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('PATH',
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', ''))
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "tox_eval_bench"
CRYS = ROOT / "data" / "sabdab" / "pdb_files"
PRED = ROOT / "data" / "predicted_structures"

import sys
sys.path.insert(0, str(ROOT / "scripts"))


def _safe(n): return re.sub(r'[^a-z0-9]+', '_', n.lower())


def _structure_path(antibody_name: str):
    """Prefer crystal structure; fall back to predicted."""
    bench = json.load(open(DATA / "tox_eval_bench_v2.json"))
    rec = next((e for e in bench if e['antibody_name'].lower() == antibody_name.lower()), None)
    if rec and rec.get('crystal_pdb_id'):
        p = CRYS / f"{str(rec['crystal_pdb_id']).lower()}.pdb"
        if p.exists():
            return str(p), 'crystal'
    p = PRED / f"{_safe(antibody_name)}.pdb"
    if p.exists():
        return str(p), 'predicted'
    return None, None


def developability_features(antibody_name: str) -> dict:
    """Real TAP-style surface features for one benchmark antibody."""
    from cdr_structural_patches import features_for_structure
    path, src = _structure_path(antibody_name)
    if path is None:
        return {"error": f"no structure for {antibody_name}"}
    f = features_for_structure(path)
    if f is None:
        return {"error": f"feature computation failed for {antibody_name}"}
    return {
        "structure_source": src,
        "cdr_aromatic_fraction": round(float(f['exp_aromatic_frac']), 4),
        "cdr_hydrophobic_fraction": round(float(f['exp_hydrophobic_frac']), 4),
        "cdr_positive_fraction": round(float(f['exp_positive_frac']), 4),
        "cdr_negative_fraction": round(float(f['exp_negative_frac']), 4),
        "note": "real SASA-weighted CDR surface features (TAP-style)",
    }


def polyreactivity_risk(antibody_name: str) -> dict:
    """
    Real polyreactivity/off-target risk proxy from surface aromatic+hydrophobic
    exposure. Calibrated to benchmark percentiles so the agent gets a relative score.
    """
    feats = developability_features(antibody_name)
    if "error" in feats:
        return feats
    # Combined stickiness = aromatic + hydrophobic surface fraction
    stick = float(feats['cdr_aromatic_fraction'] + feats['cdr_hydrophobic_fraction'])
    # Calibrate against benchmark distribution
    df = pd.read_csv(DATA / "tox_eval_bench_v2.csv")
    ref = (df['cdr_aromaticity_crystal'].fillna(df['cdr_aromaticity_predicted'])).dropna()
    pct = float((ref < feats['cdr_aromatic_fraction']).mean())
    return {
        "stickiness_score": round(stick, 4),
        "aromatic_percentile": round(pct, 3),
        "risk_band": "elevated" if pct > 0.66 else "moderate" if pct > 0.33 else "low",
        "note": "polyreactivity proxy from real surface aromatic+hydrophobic exposure; "
                "NOTE per benchmark, this signal is confounded by therapeutic class",
    }


def faers_record(antibody_name: str) -> dict:
    """Ground-truth pharmacovigilance label for validation (NOT given to agents)."""
    bench = json.load(open(DATA / "tox_eval_bench_v2.json"))
    rec = next((e for e in bench if e['antibody_name'].lower() == antibody_name.lower()), None)
    if not rec:
        return {"error": "not in benchmark"}
    return {
        "toxicity_label": rec['toxicity_label'],
        "faers_ror": rec.get('faers_ror'),
        "toxicity_mechanism": rec.get('toxicity_mechanism'),
    }


if __name__ == "__main__":
    # Direct unit test — no API key needed
    for ab in ["atezolizumab", "bevacizumab", "dupilumab", "certolizumab"]:
        print(f"\n=== {ab} ===")
        print(" dev:", developability_features(ab))
        print(" tox:", polyreactivity_risk(ab))
        print(" faers(truth):", faers_record(ab))
