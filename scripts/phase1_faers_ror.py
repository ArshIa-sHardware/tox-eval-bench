"""
Phase 1 Step 1: FAERS quarterly data download, mAb filtering, ROR computation.
Output: data/tox_eval_bench/faers_mab_ror.csv
"""

import os
import re
import ssl
import zipfile
import urllib.request
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import chi2_contingency

OUT_DIR = Path(__file__).parent.parent / "data" / "tox_eval_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# FDA uses a self-signed cert on fis.fda.gov; bypass verification
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE

# FAERS quarterly files — FDA naming uses uppercase Q (2025Q4)
FAERS_BASE = "https://fis.fda.gov/content/Exports/"
QUARTERS = [
    "faers_ascii_2025Q4.zip",
    "faers_ascii_2025Q3.zip",
    "faers_ascii_2025Q2.zip",
    "faers_ascii_2025Q1.zip",
]

MAB_PATTERN = re.compile(
    r'\b\w*(?:mab|zumab|ximab|umab|imab|limab|mumab|tumab|kumab|'
    r'lumab|numab|pumab|rubmab|sumab|vumab|wumab)\b',
    re.IGNORECASE
)

# MedDRA keyword substrings (partial match) grouped by mechanism.
# FAERS PTs use composite names like "immune-mediated hepatic disorder",
# so we match substrings rather than exact terms.
HEPATO_KEYWORDS = [
    "hepatotoxic", "liver injury", "hepatitis", "jaundice",
    "alanine aminotransfer", "aspartate aminotransfer",
    "liver disorder", "hepatic failure", "hepatic disorder",
    "liver failure", "liver toxicity", "hepatic toxicity",
]
IMMUNE_KEYWORDS = [
    "cytokine release", "cytokine storm", "anaphylax",
    "immune-mediated", "immune mediated",
    "colitis", "enterocolitis", "pneumonitis", "myocarditis",
    "thyroiditis", "adrenal insufficien", "hypophysitis",
    "immune-related", "autoimmune",
]
OFF_TARGET_KEYWORDS = [
    "off-target", "polyreactiv", "normal tissue bind",
    "infusion related", "infusion-related",
]


def classify_ae(pt: str) -> str | None:
    """Classify MedDRA PT into mechanism class using partial string matching."""
    for kw in HEPATO_KEYWORDS:
        if kw in pt:
            return "hepatotoxicity"
    for kw in IMMUNE_KEYWORDS:
        if kw in pt:
            return "immune_related"
    for kw in OFF_TARGET_KEYWORDS:
        if kw in pt:
            return "off_target"
    return None


def download_faers_quarter(fname: str, dest_dir: Path) -> Path:
    """Download one FAERS quarterly zip if not cached."""
    dest = dest_dir / fname
    if dest.exists():
        print(f"  cached: {fname}")
        return dest
    url = FAERS_BASE + fname
    print(f"  downloading {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=120) as r:
            with open(dest, 'wb') as f:
                f.write(r.read())
    except Exception as e:
        print(f"  WARN: could not download {fname}: {e}")
        return None
    return dest


def extract_drug_reaction_table(zip_path: Path, tmp_dir: Path):
    """Extract DRUG and REAC tables from FAERS zip, return merged DataFrame."""
    if zip_path is None or not zip_path.exists():
        return None
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            names = z.namelist()
            drug_files = [n for n in names if re.search(r'DRUG\w*\.txt', n, re.I)]
            reac_files = [n for n in names if re.search(r'REAC\w*\.txt', n, re.I)]
            demo_files = [n for n in names if re.search(r'DEMO\w*\.txt', n, re.I)]
            if not drug_files or not reac_files:
                print(f"  WARN: no DRUG/REAC files in {zip_path.name}")
                return None
            z.extractall(tmp_dir)
    except Exception as e:
        print(f"  WARN: could not extract {zip_path.name}: {e}")
        return None

    # Zip files nest files under ASCII/ subdir; use extracted path directly
    drug_df = pd.read_csv(tmp_dir / drug_files[0], sep='$', encoding='latin1',
                          on_bad_lines='skip', low_memory=False, header=0)
    reac_df = pd.read_csv(tmp_dir / reac_files[0], sep='$', encoding='latin1',
                          on_bad_lines='skip', low_memory=False, header=0)

    # Standardize column names to lowercase
    drug_df.columns = [c.lower().strip() for c in drug_df.columns]
    reac_df.columns = [c.lower().strip() for c in reac_df.columns]

    # Filter to mAbs by drug name
    drug_name_col = 'drugname' if 'drugname' in drug_df.columns else 'prod_ai'
    drug_df['is_mab'] = drug_df[drug_name_col].astype(str).str.match(
        MAB_PATTERN, na=False
    )
    mab_drugs = drug_df[drug_df['is_mab']].copy()
    mab_drugs['drug_clean'] = mab_drugs[drug_name_col].str.lower().str.strip()

    merged = mab_drugs[['primaryid', 'drug_clean']].merge(
        reac_df[['primaryid', 'pt']], on='primaryid', how='inner'
    )
    merged['pt_lower'] = merged['pt'].str.lower().str.strip()
    return merged


def compute_ror(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Reporting Odds Ratio per (drug, AE_class) pair.
    ROR = (a/b) / (c/d) where:
      a = drug WITH AE, b = drug WITHOUT AE
      c = other drugs WITH AE, d = other drugs WITHOUT AE
    Threshold: ROR >= 2, chi2 >= 4, n_reports >= 3
    """
    df['ae_class'] = df['pt_lower'].apply(classify_ae)
    df_ae = df[df['ae_class'].notna()].copy()

    if df_ae.empty:
        return pd.DataFrame()

    total_reports = df['primaryid'].nunique()
    results = []

    for (drug, ae_class), grp in df_ae.groupby(['drug_clean', 'ae_class']):
        a = grp['primaryid'].nunique()  # drug + AE
        if a < 3:
            continue

        drug_total = df[df['drug_clean'] == drug]['primaryid'].nunique()
        ae_total = df_ae[df_ae['ae_class'] == ae_class]['primaryid'].nunique()

        b = drug_total - a  # drug without AE
        c = ae_total - a    # other drugs with AE
        d = total_reports - a - b - c  # other drugs without AE

        if b <= 0 or c <= 0 or d <= 0:
            continue

        ror = (a / b) / (c / d)
        # Chi-square via 2x2 contingency
        try:
            chi2, _, _, _ = chi2_contingency([[a, b], [c, d]])  # (statistic, pvalue, dof, expected)
        except Exception:
            chi2 = 0.0

        if ror >= 2.0 and chi2 >= 4.0:
            results.append({
                'drug_name': drug,
                'ae_class': ae_class,
                'n_reports': a,
                'ror': round(ror, 3),
                'chi2': round(chi2, 3),
            })

    return pd.DataFrame(results).sort_values('ror', ascending=False)


def main():
    import tempfile
    raw_dir = OUT_DIR / "faers_raw"
    raw_dir.mkdir(exist_ok=True)

    all_dfs = []
    for q in QUARTERS:
        print(f"\nProcessing {q}")
        zip_path = download_faers_quarter(q, raw_dir)
        with tempfile.TemporaryDirectory() as tmp:
            df = extract_drug_reaction_table(zip_path, Path(tmp))
            if df is not None:
                all_dfs.append(df)
                print(f"  extracted {len(df)} drug-reaction pairs, "
                      f"{df['drug_clean'].nunique()} mAbs")

    if not all_dfs:
        print("ERROR: no FAERS data extracted — check download URLs")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.drop_duplicates(subset=['primaryid', 'drug_clean', 'pt_lower'], inplace=True)
    print(f"\nCombined: {len(combined)} unique drug-reaction pairs, "
          f"{combined['drug_clean'].nunique()} distinct mAbs")

    ror_df = compute_ror(combined)
    print(f"\nROR threshold passed (ROR>=2, chi2>=4, n>=3): {len(ror_df)} signals")

    out_path = OUT_DIR / "faers_mab_ror.csv"
    ror_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(ror_df.head(20).to_string())


if __name__ == "__main__":
    main()
