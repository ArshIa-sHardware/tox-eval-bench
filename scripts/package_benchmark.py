"""
Package Tox-Eval Bench into a releasable artifact:
  1. Add reproducible stratified train/test splits (70/30 by label).
  2. Write final benchmark JSON/CSV with splits.
  3. Emit a manifest of counts for the datasheet.
"""
import json, random
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent.parent / "data" / "tox_eval_bench"
SEED = 42


def main():
    bench = json.load(open(DATA / "tox_eval_bench_v2.json"))

    # Stratified 70/30 split by (label, has_crystal_structure) for balance
    strata = {}
    for e in bench:
        key = (e['toxicity_label'], bool(e['has_crystal_structure']))
        strata.setdefault(key, []).append(e)

    rng = random.Random(SEED)
    for key, group in strata.items():
        rng.shuffle(group)
        n_test = max(1, round(len(group) * 0.30))
        for i, e in enumerate(group):
            e['split'] = 'test' if i < n_test else 'train'

    # Write final artifact
    json.dump(bench, open(DATA / "tox_eval_bench_final.json", "w"), indent=2, default=str)
    df = pd.DataFrame(bench)
    df.to_csv(DATA / "tox_eval_bench_final.csv", index=False)

    # Manifest
    m = {
        "n_total": len(bench),
        "by_label": df['toxicity_label'].value_counts().to_dict(),
        "by_split": df['split'].value_counts().to_dict(),
        "by_label_split": {f"{l}|{s}": int(((df.toxicity_label==l)&(df.split==s)).sum())
                           for l in df.toxicity_label.unique() for s in ['train','test']},
        "with_crystal": int(df['has_crystal_structure'].sum()),
        "with_predicted": int(df['has_predicted_structure'].sum()),
        "with_crystal_aromaticity": int(df['cdr_aromaticity_crystal'].notna().sum()),
        "with_flexibility": int(df['cdr_flexibility_itsflexible'].notna().sum()),
    }
    json.dump(m, open(DATA / "benchmark_manifest.json", "w"), indent=2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
