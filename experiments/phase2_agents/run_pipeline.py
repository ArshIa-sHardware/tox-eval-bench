"""
Phase 2: Run the tri-agent debate pipeline on a batch of antibody candidates.
Requires ANTHROPIC_API_KEY environment variable.

Usage:
    export ANTHROPIC_API_KEY=your_key_here
    python experiments/phase2_agents/run_pipeline.py
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.agents import AgentOrchestrator

# Sample antibody sequences for testing (real ones from known antibodies)
# These are CDR-H3 regions + framework — replace with 4D model output in Phase 3
TEST_SEQUENCES = [
    "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYWMSWVRQAPGKGLEWVANIKQDGSEKYYVDSVKGRFTISRDNAKNSLYLQMNSLRAEDTAVYYCARDLGYDSSGYFDYWGQGTLVTVSS",
    "QVQLQESGPGLVKPSQTLSLTCTVSGYSITSDYAWNWIRQHPGKGLEWIGYISYDGSNNYNPSLKSRVTISVDTSKNQFSLKLSSVTAADTAVYYCARIDEGMDYWGQGTLVTVSS",
    "EVQLLESGGGLVQPGGSLRLSCAASGFTFSGYGMSWVRQAPGKGLEWVSYISSGSTYIYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARDQGLGFDYWGQGTLVTVSS",
]

TARGET_PDB = "6VXX"  # SARS-CoV-2 spike protein RBD


if __name__ == "__main__":
    if "ANTHROPIC_API_KEY" not in os.environ:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable first.")
        print("  export ANTHROPIC_API_KEY=your_key_here")
        sys.exit(1)

    print("=" * 60)
    print("Virtual Pre-Clinical Trial — Multi-Agent Debate Pipeline")
    print(f"Target: {TARGET_PDB} | Candidates: {len(TEST_SEQUENCES)}")
    print("=" * 60)

    orchestrator = AgentOrchestrator(
        model="claude-opus-4-8",
        max_debate_rounds=3,
        binding_threshold=-8.0,
        cross_reactivity_threshold=0.3,
    )

    stats = orchestrator.run_batch(TEST_SEQUENCES, TARGET_PDB, verbose=True)

    print("\n" + "=" * 60)
    print("PIPELINE RESULTS")
    print("=" * 60)
    print(f"Total candidates:       {stats['total_candidates']}")
    print(f"Approved:               {stats['approved']}")
    print(f"Rejected:               {stats['rejected']}")
    print(f"In Silico Survival Rate:{stats['in_silico_survival_rate']:.1%}")
    print(f"Mutation attempts:      {stats['mutation_attempts']}")
    print(f"Mutation success rate:  {stats['mutation_success_rate']:.1%}")
    print(f"Avg debate rounds:      {stats['avg_debate_rounds']:.1f}")

    out_path = "experiments/phase2_agents/pipeline_results.json"
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2, default=str)
    print(f"\nFull results saved to {out_path}")
