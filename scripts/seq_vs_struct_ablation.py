"""
Sequence vs Structure Ablation for CDR Aromaticity
===================================================
Critical test (peer review): if sequence-only aromaticity matches the structural
(SASA-weighted) AUC, the structural contribution collapses.

Sequence aromaticity = count(F+W+Y in CDR residues) / total CDR residue count
Structural aromaticity = exp_aromatic_frac from confirmatory_features.csv
                         (SASA-weighted F/W/Y fraction over IMGT CDR residues)

Two comparisons run:
  1. Full uncontrolled (all confirmed vs all tolerated in the features file)
  2. Class-controlled: non-IO only (excludes PD-1/PD-L1/CTLA-4 confirmed mAbs)

ANARCI used for CDR extraction; falls back to a regex-based naive parser if unavailable.
"""
import sys, warnings, json, re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "tox_eval_bench"

# ── IO drug names (PD-1 / PD-L1 / CTLA-4 confirmed) to exclude under class control
IO_CONFIRMED = {
    'atezolizumab','avelumab','durvalumab',     # PD-L1
    'nivolumab','pembrolizumab','cemiplimab',    # PD-1
    'ipilimumab','tremelimumab',                # CTLA-4
    'dostarlimab',
}

# IMGT CDR residue ranges (simplified) — used only if ANARCI unavailable
# H1: 27-38, H2: 56-65, H3: 105-117; L1: 27-38, L2: 56-65, L3: 105-117
# We use a simple heuristic: extract subsequences by known loop length windows
AROMATIC_AA = set('FWY')


def anarci_cdr_residues(seq, chain_type):
    """Return CDR residue strings using ANARCI IMGT numbering."""
    try:
        from anarci import anarci as run_anarci
        results, _, _ = run_anarci([('ab', seq)], scheme='imgt', output=False)
        if not results or not results[0]:
            return None
        numbering = results[0][0][0]  # [(resnum, aa), ...]
        # IMGT CDR positions: H1=27-38, H2=56-65, H3=105-117; L same
        if chain_type == 'H':
            cdr_ranges = [(27,38),(56,65),(105,117)]
        else:
            cdr_ranges = [(27,38),(56,65),(105,117)]
        cdr_seq = ''
        for num, aa in numbering:
            pos = num[0]
            if any(lo <= pos <= hi for lo,hi in cdr_ranges):
                if aa != '-':
                    cdr_seq += aa
        return cdr_seq if cdr_seq else None
    except Exception:
        return None


def fallback_cdr_residues(seq):
    """
    Rough CDR extraction without ANARCI.
    Uses Chothia-style approximate positions for a 120-130 aa Fv chain.
    Returns concatenated CDR residues as a string.
    """
    n = len(seq)
    if n < 80:
        return seq  # too short — return all
    # Very rough: H1≈26-35, H2≈50-65, H3≈95-102 (Chothia, 1-indexed)
    # L1≈24-40, L2≈55-62, L3≈89-97
    # For a single chain we can't distinguish H/L, so use union of windows
    cdr_idx = set()
    for lo, hi in [(26,35),(50,65),(95,105)]:  # 0-indexed
        cdr_idx.update(range(lo, min(hi+1, n)))
    return ''.join(seq[i] for i in sorted(cdr_idx))


def sequence_aromaticity(h_seq, l_seq):
    """CDR aromatic fraction from sequence alone (no structure)."""
    cdr_h = anarci_cdr_residues(h_seq, 'H')
    cdr_l = anarci_cdr_residues(l_seq, 'L')
    if cdr_h is None:
        cdr_h = fallback_cdr_residues(h_seq)
    if cdr_l is None:
        cdr_l = fallback_cdr_residues(l_seq)
    combined = cdr_h + cdr_l
    if not combined:
        return np.nan
    return sum(1 for aa in combined if aa in AROMATIC_AA) / len(combined)


def bootstrap_auc(y, scores, n=5000, seed=0):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], scores[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def report(label_str, df_sub):
    conf = df_sub[df_sub.label == 'confirmed']
    tol  = df_sub[df_sub.label == 'tolerated']
    nc, nt = len(conf), len(tol)

    if nc < 3 or nt < 3:
        print(f"  {label_str}: skipped (n confirmed={nc}, n tolerated={nt})")
        return

    y = np.r_[np.ones(nc), np.zeros(nt)]

    def stat(col, name):
        c_vals = conf[col].dropna().values
        t_vals = tol[col].dropna().values
        y_sub = np.r_[np.ones(len(c_vals)), np.zeros(len(t_vals))]
        vals = np.r_[c_vals, t_vals]
        if len(np.unique(y_sub)) < 2 or len(vals) < 4:
            print(f"    {name}: insufficient data")
            return
        auc = roc_auc_score(y_sub, vals)
        lo, hi = bootstrap_auc(y_sub, vals)
        _, p = mannwhitneyu(c_vals, t_vals, alternative='greater')
        print(f"    {name:30s} AUC={auc:.3f}  CI=[{lo:.3f},{hi:.3f}]  "
              f"p={p:.4f}  n_conf={len(c_vals)}  n_tol={len(t_vals)}")

    print(f"\n  [{label_str}]")
    stat('exp_aromatic_frac', 'Structural (SASA-weighted)')
    stat('seq_aromatic_frac', 'Sequence-only (count-based)')
    stat('seq_aromatic_heavy', 'Sequence VH CDR only')
    stat('seq_aromatic_light', 'Sequence VL CDR only')


def main():
    # Load structural features
    struct = pd.read_csv(DATA / "confirmatory_features.csv")  # name, label, exp_aromatic_frac
    # Load sequences
    seqs = pd.read_csv(DATA / "bench_sequences.csv")          # antibody_name, label, H, L
    seqs = seqs.rename(columns={'antibody_name': 'name'})

    # Merge on name (some antibodies may be in seqs but not struct — that's ok)
    df = struct.merge(seqs[['name','H','L']], on='name', how='left')

    print(f"Loaded {len(df)} antibodies with structural data.")
    print(f"  confirmed: {(df.label=='confirmed').sum()}, tolerated: {(df.label=='tolerated').sum()}")

    # Check ANARCI availability
    try:
        import anarci
        print("  ANARCI: available ✓")
        anarci_ok = True
    except ImportError:
        print("  ANARCI: NOT available — using fallback CDR extraction (less accurate)")
        anarci_ok = False

    # Compute sequence aromaticity
    print("\nComputing sequence aromaticity...")
    seq_all, seq_h, seq_l = [], [], []
    for _, row in df.iterrows():
        h = str(row['H']) if pd.notna(row.get('H')) else ''
        l = str(row['L']) if pd.notna(row.get('L')) else ''
        if not h or not l:
            seq_all.append(np.nan); seq_h.append(np.nan); seq_l.append(np.nan)
            continue

        cdr_h = anarci_cdr_residues(h, 'H') or fallback_cdr_residues(h)
        cdr_l = anarci_cdr_residues(l, 'L') or fallback_cdr_residues(l)
        combined = cdr_h + cdr_l

        frac_h = sum(1 for aa in cdr_h if aa in AROMATIC_AA) / len(cdr_h) if cdr_h else np.nan
        frac_l = sum(1 for aa in cdr_l if aa in AROMATIC_AA) / len(cdr_l) if cdr_l else np.nan
        frac_all = sum(1 for aa in combined if aa in AROMATIC_AA) / len(combined) if combined else np.nan

        seq_all.append(frac_all)
        seq_h.append(frac_h)
        seq_l.append(frac_l)

    df['seq_aromatic_frac']  = seq_all
    df['seq_aromatic_heavy'] = seq_h
    df['seq_aromatic_light'] = seq_l

    # Save enriched features
    out = DATA / "seq_vs_struct_features.csv"
    df.to_csv(out, index=False)
    print(f"Saved features to {out.name}")

    print("\n" + "="*70)
    print("ABLATION RESULTS: Sequence vs Structure Aromaticity")
    print("="*70)

    # 1. Uncontrolled (all confirmed vs all tolerated)
    report("UNCONTROLLED (all confirmed vs all tolerated)", df)

    # 2. Class-controlled: drop IO confirmed mAbs
    df_ctrl = df[~df['name'].isin(IO_CONFIRMED)].copy()
    report("CLASS-CONTROLLED (non-IO confirmed only)", df_ctrl)

    # 3. Correlation between sequence and structural metrics
    both = df[['exp_aromatic_frac','seq_aromatic_frac']].dropna()
    if len(both) >= 5:
        r = np.corrcoef(both['exp_aromatic_frac'], both['seq_aromatic_frac'])[0,1]
        print(f"\n  Pearson r(structural, sequence): {r:.3f}  (n={len(both)})")
        if r > 0.9:
            print("  ⚠ HIGH CORRELATION: sequence and structure nearly identical — "
                  "structural SASA weighting adds minimal information.")
        elif r > 0.7:
            print("  MODERATE CORRELATION: structural SASA adds some signal beyond sequence.")
        else:
            print("  LOW CORRELATION: structural metric captures information beyond sequence.")

    print("\n" + "="*70)
    print("INTERPRETATION GUIDE")
    print("="*70)
    print("""
  If seq AUC ≈ struct AUC:
    → Structural claim collapses to sequence composition.
    → Reframe as 'CDR aromatic composition' (simpler, still novel for toxicity).
    → Keep structural analysis as methodological validation.

  If struct AUC >> seq AUC:
    → SASA-weighting (surface exposure) adds genuine information.
    → Structural claim stands; surface exposure matters, not just composition.

  If struct AUC >> seq AUC BUT only on crystal structures:
    → Implies SASA accuracy drives the signal — supports the crystal-only finding.
    → Include this as evidence for why crystal structures are required.
""")


if __name__ == "__main__":
    main()
