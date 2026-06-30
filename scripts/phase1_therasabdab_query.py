"""
Phase 1 Step 2: Query Thera-SAbDab for PDB IDs of FAERS-confirmed mAbs.
Input:  data/tox_eval_bench/faers_mab_ror.csv
Output: data/tox_eval_bench/therasabdab_hits.csv
        data/tox_eval_bench/missing_structures.txt  (mAbs needing ABodyBuilder3)
"""

import ssl
import json
import time
import urllib.request
import urllib.parse
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "tox_eval_bench"

# Thera-SAbDab summary file (pre-downloaded) OR API
THERASABDAB_SUMMARY_URL = (
    "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/cdrsearch/"
    "?scheme=chothia&resolution=3.5&rfactor=0.3&packing=1&Hchain=True&Lchain=True"
    "&lattice=None&sabdab_mAb=True&format=tsv"
)
# Direct download of entire SAbDab therapeutic summary
THERASABDAB_ALL_URL = (
    "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/search/"
    "?therapeutic=True&format=summary"
)

_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE


def load_faers_confirmed() -> list[str]:
    """Load FAERS-confirmed mAb drug names."""
    faers_csv = DATA_DIR / "faers_mab_ror.csv"
    if not faers_csv.exists():
        print(f"WARN: {faers_csv} not found — using example list for testing")
        return [
            "ipilimumab", "nivolumab", "pembrolizumab", "atezolizumab",
            "durvalumab", "cemiplimab", "tremelimumab",  # immune-related AEs
            "trastuzumab", "bevacizumab", "rituximab",   # control tolerated
        ]
    df = pd.read_csv(faers_csv)
    return df['drug_name'].str.lower().str.strip().unique().tolist()


LOCAL_SABDAB = Path(__file__).parent.parent / "data" / "sabdab" / "sabdab_summary_all.tsv"


def fetch_therasabdab_summary() -> pd.DataFrame:
    """Load SAbDab summary — prefer local cache (already downloaded), else network."""
    if LOCAL_SABDAB.exists() and LOCAL_SABDAB.stat().st_size > 100_000:
        print(f"Using local SAbDab summary: {LOCAL_SABDAB.stat().st_size // 1024}KB, "
              f"{sum(1 for _ in open(LOCAL_SABDAB))} rows")
        return pd.read_csv(LOCAL_SABDAB, sep='\t', low_memory=False)

    cache_path = DATA_DIR / "therasabdab_summary_raw.tsv"
    if cache_path.exists() and cache_path.stat().st_size > 10000:
        print(f"Using cached download: {cache_path}")
        return pd.read_csv(cache_path, sep='\t', low_memory=False)

    print("Downloading SAbDab summary ...")
    urls_to_try = [
        "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/search/?all=True&format=summary",
        "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/search/?therapeutic=True&format=summary",
    ]
    for url in urls_to_try:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            r = urllib.request.urlopen(req, context=_SSL_CTX, timeout=120)
            data = r.read()
            r.close()
            cache_path.write_bytes(data)
            try:
                df = pd.read_csv(cache_path, sep='\t', low_memory=False)
                print(f"  Downloaded {len(df)} entries")
                return df
            except Exception:
                pass
        except Exception as e:
            print(f"  WARN {url}: {e}")
    return pd.DataFrame()


def match_mabs_to_pdbs(
    drug_names: list[str], sabdab_df: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """
    Match FAERS mAb names to Thera-SAbDab PDB entries.
    Returns (hits_df, missing_names).
    """
    # Drug name columns in SAbDab: 'compound' is the primary field (contains INN names)
    name_cols = ['compound'] + [
        c for c in sabdab_df.columns
        if any(k in c.lower() for k in ('name', 'inn', 'drug', 'mab'))
        and c != 'compound'
    ]
    name_cols = [c for c in name_cols if c in sabdab_df.columns]
    print(f"SAbDab columns: {list(sabdab_df.columns[:15])}")
    print(f"Searching in columns: {name_cols}")

    # Normalize all string columns for matching
    sabdab_lower = sabdab_df.copy()
    for col in sabdab_df.select_dtypes(include='object').columns:
        sabdab_lower[col + '_lower'] = sabdab_df[col].astype(str).str.lower()

    hits = []
    missing = []
    for drug in drug_names:
        matched = False
        for col in name_cols:
            col_l = col + '_lower'
            if col_l not in sabdab_lower.columns:
                continue
            rows = sabdab_lower[sabdab_lower[col_l].str.contains(drug, regex=False, na=False)]
            if len(rows) > 0:
                for _, row in rows.iterrows():
                    pdb_col = next((c for c in sabdab_df.columns if 'pdb' in c.lower()), None)
                    res_col = next((c for c in sabdab_df.columns if 'resol' in c.lower()), None)
                    hits.append({
                        'drug_name': drug,
                        'pdb_id': row.get(pdb_col, '') if pdb_col else '',
                        'resolution_angstrom': row.get(res_col, None) if res_col else None,
                        'sabdab_row': json.dumps(dict(row), default=str)[:200],
                    })
                matched = True
                break
        if not matched:
            missing.append(drug)

    hits_df = pd.DataFrame(hits) if hits else pd.DataFrame(
        columns=['drug_name', 'pdb_id', 'resolution_angstrom', 'sabdab_row']
    )
    return hits_df, missing


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    drug_names = load_faers_confirmed()
    print(f"\nSearching for {len(drug_names)} FAERS-confirmed mAbs in Thera-SAbDab")

    sabdab_df = fetch_therasabdab_summary()
    if sabdab_df.empty:
        print("ERROR: Could not download Thera-SAbDab summary")
        return

    hits_df, missing = match_mabs_to_pdbs(drug_names, sabdab_df)

    out_hits = DATA_DIR / "therasabdab_hits.csv"
    out_miss = DATA_DIR / "missing_structures.txt"

    hits_df.to_csv(out_hits, index=False)
    out_miss.write_text('\n'.join(missing))

    print(f"\nResults:")
    print(f"  Found in Thera-SAbDab: {hits_df['drug_name'].nunique()} mAbs ({len(hits_df)} PDB entries)")
    print(f"  Missing (need ABodyBuilder3): {len(missing)}")
    print(f"  Saved: {out_hits}")
    if not hits_df.empty:
        print(hits_df[['drug_name', 'pdb_id', 'resolution_angstrom']].head(10).to_string())


if __name__ == "__main__":
    main()
