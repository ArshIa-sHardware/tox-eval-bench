"""
Match Tox-Eval Bench antibodies (confirmed + expanded tolerated) to Thera-SAbDab
heavy/light sequences for structure prediction. Handles biosimilar suffixes.
Output: data/tox_eval_bench/bench_sequences.csv
"""
import json, re
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent.parent / "data" / "tox_eval_bench"
SAB = Path(__file__).parent.parent / "data" / "sabdab" / "therasabdab_full.csv"


def base_name(n):
    # strip biosimilar suffix like '-atto', '-aacf', ' pegol', etc.
    n = n.lower().strip()
    n = re.sub(r'\s+pegol$', '', n)
    n = re.sub(r'-[a-z]{3,4}$', '', n)  # -atto, -aacf, -jome, -aooe
    n = re.sub(r'\\\\.*$', '', n)        # 'nivolumab\\relatlimab' -> nivolumab
    n = n.split('\\')[0].split('/')[0].strip()
    return n


def main():
    df = pd.read_csv(SAB)
    df['t'] = df['Therapeutic'].astype(str).str.lower().str.strip()
    seqmap = {}
    for _, r in df.iterrows():
        if pd.notna(r['HeavySequence']) and pd.notna(r['LightSequence']):
            seqmap[r['t']] = (r['HeavySequence'], r['LightSequence'])

    bench = json.load(open(DATA / "tox_eval_bench.json"))
    confirmed = [(e['antibody_name'], 'confirmed') for e in bench
                 if e['toxicity_label'] == 'FAERS-signal-confirmed']
    tol = [('bevacizumab','tolerated'),('canakinumab','tolerated'),
           ('panitumumab','tolerated'),('natalizumab','tolerated')]
    exp = pd.read_csv(DATA / "tolerated_expanded.csv")
    tol += [(r['antibody_name'], 'tolerated') for _, r in exp.iterrows()]

    rows, missing = [], []
    seen = set()
    for name, label in confirmed + tol:
        if name in seen:
            continue
        seen.add(name)
        key = name.lower().strip()
        seq = seqmap.get(key) or seqmap.get(base_name(name))
        if seq is None:
            missing.append(name)
            continue
        rows.append({'antibody_name': name, 'label': label,
                     'H': seq[0], 'L': seq[1]})

    out = pd.DataFrame(rows)
    out.to_csv(DATA / "bench_sequences.csv", index=False)
    nc = (out.label=='confirmed').sum(); nt = (out.label=='tolerated').sum()
    print(f"Matched sequences: {len(out)} ({nc} confirmed, {nt} tolerated)")
    print(f"Missing (no Thera-SAbDab seq): {len(missing)} -> {missing}")


if __name__ == "__main__":
    main()
