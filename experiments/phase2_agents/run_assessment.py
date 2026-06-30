"""
Run the tri-agent antibody safety-assessment pipeline against Tox-Eval Bench.

Usage:
    export ANTHROPIC_API_KEY=...
    python experiments/phase2_agents/run_assessment.py --sample 5    # cheap test
    python experiments/phase2_agents/run_assessment.py               # full benchmark

--sample N runs a class-balanced subset (cheap). Omit for the full run.
"""
import os, sys, json, argparse, random
from pathlib import Path

os.environ.setdefault('PATH',
    '/Users/irene/Library/Python/3.13/lib/python/site-packages/hmmer/data/bin:'
    + os.environ.get('PATH', ''))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "tox_eval_bench"


def load_antibodies(sample=None, seed=42):
    bench = json.load(open(DATA / "tox_eval_bench_v2.json"))
    # only those with a usable structure (crystal preferred)
    usable = [e for e in bench if e.get('has_crystal_structure') or e.get('has_predicted_structure')]
    abs_ = [{"antibody_name": e['antibody_name'], "true_label": e['toxicity_label']} for e in usable]
    if sample:
        conf = [a for a in abs_ if a['true_label'] == 'FAERS-signal-confirmed']
        tol = [a for a in abs_ if a['true_label'] == 'clinically-tolerated']
        random.Random(seed).shuffle(conf); random.Random(seed).shuffle(tol)
        k = max(1, sample // 2)
        abs_ = conf[:k] + tol[:k]
    return abs_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="class-balanced subset size")
    ap.add_argument("--model", default="claude-opus-4-8")
    ap.add_argument("--variant", default="full", choices=["full", "no_caveat", "single"],
                    help="ablation variant")
    args = ap.parse_args()

    if "ANTHROPIC_API_KEY" not in os.environ:
        print("ERROR: set ANTHROPIC_API_KEY to run the LLM agents.")
        print("(The scoring backend and deterministic validation run without a key:")
        print(" python scripts/pipeline_validation.py)")
        sys.exit(1)

    from src.agents.orchestrator import AgentOrchestrator
    antibodies = load_antibodies(sample=args.sample)
    print(f"Assessing {len(antibodies)} antibodies | model={args.model} | variant={args.variant}\n")

    orch = AgentOrchestrator(model=args.model, variant=args.variant)
    stats = orch.run_batch(antibodies, verbose=True)
    stats["variant"] = args.variant

    print("\n" + "=" * 50)
    print(f"Assessed: {stats['n_assessed']} | scored: {stats['n_scored']}")
    if stats.get('accuracy') is not None:
        print(f"Accuracy vs FAERS labels: {stats['accuracy']:.2%}")
    if stats.get('auc') is not None:
        print(f"AUC (toxicity_probability vs FAERS): {stats['auc']:.3f}")

    tag = f"{args.variant}_{'sample' if args.sample else 'full'}"
    out = DATA / f"agent_assessment_{tag}.json"
    json.dump(stats, open(out, "w"), indent=2, default=str)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
