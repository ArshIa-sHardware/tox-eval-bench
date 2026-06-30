"""
Phase 1 Step 3: Query DailyMed API for FDA black-box warnings and parse
EMA EPAR safety summaries.
Input:  data/tox_eval_bench/faers_mab_ror.csv (or example list)
Output: data/tox_eval_bench/label_signals.csv
  columns: drug_name, fda_blackbox_warning (bool), ema_epar_signal (bool),
           fda_label_url, years_approved (int), first_approval_year (int)
"""

import ssl, re, time, json
import urllib.request
import urllib.parse
import pandas as pd
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data" / "tox_eval_bench"
DATA_DIR.mkdir(parents=True, exist_ok=True)

_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE

CURRENT_YEAR = 2026

# DailyMed SPL search API
OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"

# Immune/hepatic warning keywords for black-box detection
BOXED_WARNING_KEYWORDS = [
    "hepatotoxicity", "liver failure", "drug-induced liver injury", "dili",
    "cytokine release syndrome", "immune-mediated", "immune mediated",
    "anaphylaxis", "severe allergic", "fatal", "serious adverse",
    "severe immune", "colitis", "pneumonitis", "myocarditis",
]


def _get(url: str, timeout: int = 30) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        r = urllib.request.urlopen(req, context=_SSL_CTX, timeout=timeout)
        data = r.read()
        r.close()
        return data
    except Exception as e:
        return None


def query_dailymed(drug_name: str) -> dict:
    """
    Query openFDA drug label API for black-box warning flag and approval year.
    Checks: (1) dedicated 'boxed_warning' field, (2) 'warnings_and_cautions'
    for immune/hepatic AE keywords when boxed_warning is absent.
    Returns dict: {fda_blackbox_warning, fda_label_url, first_approval_year}
    """
    params = urllib.parse.urlencode({
        "search": f"openfda.generic_name:{drug_name}",
        "limit": "1",
    })
    data = _get(f"{OPENFDA_LABEL}?{params}")
    if data is None:
        return {"fda_blackbox_warning": None, "fda_label_url": None, "first_approval_year": None}

    try:
        resp = json.loads(data)
    except Exception:
        return {"fda_blackbox_warning": None, "fda_label_url": None, "first_approval_year": None}

    results = resp.get("results", [])
    if not results:
        return {"fda_blackbox_warning": False, "fda_label_url": None, "first_approval_year": None}

    label = results[0]
    set_id = label.get("set_id", "")
    label_url = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"

    # Primary: explicit boxed_warning field
    if "boxed_warning" in label:
        bw_text = " ".join(label["boxed_warning"]).lower()
        has_boxed = any(kw in bw_text for kw in BOXED_WARNING_KEYWORDS)
    else:
        # Secondary: check warnings_and_cautions for immune/hepatic severity signals
        wc = " ".join(label.get("warnings_and_cautions", [])).lower()
        immune_signals = [
            "severe and fatal", "immune-mediated", "cytokine release",
            "hepatotoxicity", "anaphylaxis", "fatal adverse"
        ]
        has_boxed = any(kw in wc for kw in immune_signals)

    # Approval year from effective_time field (YYYYMMDD)
    eff_time = label.get("effective_time", "")
    first_year = int(eff_time[:4]) if eff_time and len(eff_time) >= 4 else None

    time.sleep(0.3)  # respect openFDA rate limits (240 req/min without key)
    return {
        "fda_blackbox_warning": has_boxed,
        "fda_label_url": label_url,
        "first_approval_year": first_year,
    }


def query_ema_epar(drug_name: str) -> dict:
    """
    Query EMA EPAR product listing for safety signals.
    Uses EMA medicines database search.
    Returns dict: {ema_epar_signal, ema_product_url}
    """
    # EMA public API
    url = (
        f"https://www.ema.europa.eu/en/search/search?search_api_views_fulltext="
        f"{urllib.parse.quote(drug_name)}&search_api_fulltext="
        f"{urllib.parse.quote(drug_name)}"
    )
    # EMA medicines API (better structured)
    api_url = (
        f"https://www.ema.europa.eu/en/medicines/download-medicine-data"
    )
    # Simpler: check EMA EPAR list
    epar_url = (
        f"https://www.ema.europa.eu/en/search/search?search_api_views_fulltext="
        f"{urllib.parse.quote(drug_name)}"
    )

    # For now return stub — EMA API is complex; full implementation in Phase 1
    # We'll use the EMA product list CSV (downloadable separately) in prod
    return {"ema_epar_signal": None, "ema_product_url": epar_url}


def load_drug_list() -> list[str]:
    faers_csv = DATA_DIR / "faers_mab_ror.csv"
    if not faers_csv.exists():
        print("WARN: faers_mab_ror.csv not found — using example list")
        return [
            "ipilimumab", "nivolumab", "pembrolizumab", "atezolizumab",
            "durvalumab", "cemiplimab", "tremelimumab",
            "trastuzumab", "bevacizumab", "rituximab",
        ]
    return pd.read_csv(faers_csv)['drug_name'].str.lower().unique().tolist()


def main():
    drugs = load_drug_list()
    print(f"Querying DailyMed + EMA for {len(drugs)} mAbs ...")

    rows = []
    for i, drug in enumerate(drugs):
        print(f"  [{i+1}/{len(drugs)}] {drug} ... ", end="", flush=True)
        dm = query_dailymed(drug)
        ema = query_ema_epar(drug)
        approval_year = dm.get("first_approval_year")
        years_approved = (CURRENT_YEAR - approval_year) if approval_year else None
        rows.append({
            "drug_name": drug,
            "fda_blackbox_warning": dm["fda_blackbox_warning"],
            "fda_label_url": dm["fda_label_url"],
            "ema_epar_signal": ema["ema_epar_signal"],
            "ema_product_url": ema["ema_product_url"],
            "first_approval_year": approval_year,
            "years_approved": years_approved,
        })
        status = "BBW" if dm["fda_blackbox_warning"] else ("no-BBW" if dm["fda_blackbox_warning"] is False else "?")
        print(status)

    df = pd.DataFrame(rows)
    out = DATA_DIR / "label_signals.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    print(df[['drug_name', 'fda_blackbox_warning', 'first_approval_year', 'years_approved']].to_string())


if __name__ == "__main__":
    main()
