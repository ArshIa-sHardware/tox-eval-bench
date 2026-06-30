"""
AgentOrchestrator — antibody safety-assessment pipeline.

Flow (per antibody):
  Biophysicist (developability) + Toxicologist (polyreactivity) → Lead Scientist
  → risk verdict + predicted label + toxicity probability.

Evaluated against Tox-Eval Bench: predicted labels are compared to held-out FAERS
pharmacovigilance labels to measure the framework's discriminative performance.
"""

import time
from dataclasses import dataclass, field, asdict

from .physicist import PhysicistAgent
from .toxicologist import ToxicologistAgent
from .lead_scientist import LeadScientistAgent


@dataclass
class AssessmentResult:
    antibody_name: str
    true_label: str = ""
    predicted_label: str = ""
    risk_verdict: str = ""
    toxicity_probability: float = 0.5
    confidence: str = ""
    biophysicist_report: str = ""
    toxicologist_report: str = ""
    lead_verdict: dict = field(default_factory=dict)
    elapsed_seconds: float = 0.0


class AgentOrchestrator:
    """
    Runs the antibody safety assessment for a batch of benchmark antibodies.

    variant:
      "full"      — multi-agent (biophysicist+toxicologist+lead), confound-aware  [default]
      "no_caveat" — multi-agent, confound warnings removed from prompts (ablation)
      "single"    — one agent with both tools, no debate (ablation)
    """

    def __init__(self, model: str = "claude-opus-4-8", variant: str = "full", **kwargs):
        self.variant = variant
        aware = (variant != "no_caveat")
        if variant == "single":
            from .single_assessor import SingleAssessorAgent
            self.single = SingleAssessorAgent(model=model, confound_aware=aware)
        else:
            self.biophysicist = PhysicistAgent(model=model)
            self.toxicologist = ToxicologistAgent(model=model, confound_aware=aware)
            self.lead_scientist = LeadScientistAgent(model=model, confound_aware=aware)

    def assess(self, antibody_name: str, true_label: str = "", verbose: bool = True) -> AssessmentResult:
        start = time.time()
        if self.variant == "single":
            if verbose:
                print(f"  [{antibody_name}] single-agent assessment")
            verdict = self.single.assess(antibody_name)
            bio = tox = ""
        else:
            if verbose:
                print(f"  [{antibody_name}] biophysicist + toxicologist → lead scientist")
            bio = self.biophysicist.evaluate(antibody_name)
            tox = self.toxicologist.evaluate(antibody_name)
            verdict = self.lead_scientist.arbitrate(antibody_name, bio, tox)
        return AssessmentResult(
            antibody_name=antibody_name,
            true_label=true_label,
            predicted_label=verdict.get("predicted_label", ""),
            risk_verdict=verdict.get("risk_verdict", ""),
            toxicity_probability=float(verdict.get("toxicity_probability", 0.5)),
            confidence=verdict.get("confidence", ""),
            biophysicist_report=bio,
            toxicologist_report=tox,
            lead_verdict=verdict,
            elapsed_seconds=time.time() - start,
        )

    def run_batch(self, antibodies: list[dict], verbose: bool = True) -> dict:
        """antibodies: list of {'antibody_name':..., 'true_label':...}"""
        results = []
        for i, ab in enumerate(antibodies):
            if verbose:
                print(f"\n[{i+1}/{len(antibodies)}] {ab['antibody_name']}")
            r = self.assess(ab['antibody_name'], ab.get('true_label', ''), verbose=verbose)
            results.append(r)
            if verbose:
                print(f"  → {r.risk_verdict} | pred={r.predicted_label} | "
                      f"p(tox)={r.toxicity_probability:.2f} | true={r.true_label}")
        return self._evaluate(results)

    def _evaluate(self, results: list[AssessmentResult]) -> dict:
        scored = [r for r in results if r.true_label and r.predicted_label]
        n = len(scored)
        correct = sum(1 for r in scored if r.predicted_label == r.true_label)
        out = {
            "n_assessed": len(results),
            "n_scored": n,
            "accuracy": correct / n if n else None,
            "results": [asdict(r) for r in results],
        }
        # AUC if probabilities + labels available
        try:
            from sklearn.metrics import roc_auc_score
            y = [1 if r.true_label == "FAERS-signal-confirmed" else 0 for r in scored]
            p = [r.toxicity_probability for r in scored]
            if len(set(y)) == 2:
                out["auc"] = roc_auc_score(y, p)
        except Exception:
            pass
        return out
