"""
Expand the clinically-tolerated class for Tox-Eval Bench, per PREREGISTRATION.

Source: Thera-SAbDab approved mAbs with 100% SI crystal structures, not in FAERS.
Filters (locked):
  1. Approved >= 5 years (Year Recommended <= 2021).
  2. Cached PDB available locally.
  3. No boxed warning RELEVANT to the immune/hepatic/off-target axis
     (re-scraped boxed_warning field; off-axis BBWs do not disqualify).
Output: data/tox_eval_bench/tolerated_expanded.csv
"""
import ssl, json, time, re, os
import urllib.request, urllib.parse
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "tox_eval_bench"
PDB_DIR = ROOT / "data" / "sabdab" / "pdb_files"

ctx = ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE

AXIS_KEYWORDS = [
    "hepatotox","liver injury","hepatic","liver failure","dili",
    "immune-mediated","immune mediated","cytokine release","colitis",
    "enterocolitis","pneumonitis","myocarditis","thyroiditis","hypophysitis",
    "adrenal","autoimmune","immune-related","infusion","anaphyla","hypersensitivit",
    "off-target",
]

def boxed_warning_axis(drug):
    """Return (has_boxed, axis_relevant, summary)."""
    p = urllib.parse.urlencode({"search": f"openfda.generic_name:{drug}", "limit":"1"})
    try:
        req = urllib.request.Request(f"https://api.fda.gov/drug/label.json?{p}",
                                     headers={"User-Agent":"Mozilla/5.0"})
        resp = json.loads(urllib.request.urlopen(req, context=ctx, timeout=30).read())
    except Exception as e:
        return (None, None, f"NOFDA:{str(e)[:30]}")
    res = resp.get("results", [{}])
    if not res:
        return (False, False, "(no FDA label)")
    label = res[0]
    has = "boxed_warning" in label
    txt = " ".join(label.get("boxed_warning", [])).lower() if has else ""
    axis = has and any(k in txt for k in AXIS_KEYWORDS)
    return (has, axis, txt[:60] if has else "(no boxed warning)")


def main():
    cand = pd.read_csv('/tmp/tolerated_candidates.csv')
    bench = json.load(open(DATA / "tox_eval_bench.json"))
    in_bench = set(e['antibody_name'].lower() for e in bench)

    # Filter: approved <= 2021 (>=5yr), cached, not already in bench, dedupe PDB
    cand['yr'] = pd.to_numeric(cand['Year Recommended'], errors='coerce')
    cand = cand[(cand['yr'] <= 2021) & (cand['cached']) & (~cand['already'])].copy()
    cand = cand.drop_duplicates(subset='pdb', keep='first')
    cand = cand.drop_duplicates(subset='Therapeutic_l', keep='first')
    print(f"After year>=5/cached/dedupe filters: {len(cand)} candidates")

    rows = []
    for _, r in cand.iterrows():
        drug = r['Therapeutic_l']
        has, axis, summ = boxed_warning_axis(drug)
        keep = (axis == False)  # keep if no axis-relevant BBW (incl. no BBW at all)
        status = "KEEP" if keep else ("DROP:on-axis-BBW" if axis else "DROP:noFDA")
        print(f"  {drug:22s} {r['pdb']} boxed={str(has):5s} axis={str(axis):5s} -> {status}  {summ}")
        if keep:
            rows.append({'antibody_name': drug, 'pdb_id': r['pdb'],
                         'year_recommended': int(r['yr']),
                         'boxed_warning_offaxis': bool(has)})
        time.sleep(0.25)

    out = pd.DataFrame(rows)
    out.to_csv(DATA / "tolerated_expanded.csv", index=False)
    print(f"\n=== {len(out)} new clinically-tolerated mAbs pass all filters ===")
    print(out[['antibody_name','pdb_id','year_recommended']].to_string())
    print(f"\nCombined tolerated class size: {len(out)} new + 7 existing = {len(out)+7}")


if __name__ == "__main__":
    main()
