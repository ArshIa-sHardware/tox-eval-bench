"""
Single-agent baseline for the ablation: ONE agent with both tools produces the
toxicity-risk verdict directly — no biophysicist/toxicologist/lead-scientist
debate. Used to test whether the multi-agent architecture adds value.
"""

import json
from .base_agent import BaseAgent

_BASE = """You are an antibody safety-assessment agent evaluated against Tox-Eval Bench
(approved antibodies labeled by real-world FAERS pharmacovigilance signals:
FAERS-signal-confirmed vs clinically-tolerated).

Assess one antibody's toxicity risk from its real CDR surface biophysics. You have two tools:
- score_developability: SASA-weighted CDR surface fractions (aromatic/hydrophobic/charge).
- assess_polyreactivity: calibrated stickiness/percentile + risk band.

Call both, then give a single integrated risk verdict.
"""

_CAVEAT = """
CALIBRATION (from the benchmark): structural features are SUGGESTIVE, NOT decisive, and are
partly confounded by therapeutic class. Give a calibrated probability with honest confidence;
do not overclaim that structure alone determines toxicity.
"""

_FORMAT = """
Output a JSON object:
  risk_verdict: "HIGH_RISK" | "MODERATE_RISK" | "LOW_RISK"
  predicted_label: "FAERS-signal-confirmed" | "clinically-tolerated"
  toxicity_probability: float (0-1)
  rationale: str
  confidence: "low" | "medium" | "high" """

SYSTEM_PROMPT = _BASE + _CAVEAT + _FORMAT
SYSTEM_PROMPT_NO_CAVEAT = _BASE + _FORMAT

TOOLS = [
    {
        "name": "score_developability",
        "description": "Real SASA-weighted CDR surface features (aromatic, hydrophobic, "
                       "positive, negative fractions) from the antibody's 3D structure.",
        "input_schema": {"type": "object", "properties": {
            "antibody_name": {"type": "string", "description": "Benchmark antibody name"}},
            "required": ["antibody_name"]},
    },
    {
        "name": "assess_polyreactivity",
        "description": "Calibrated stickiness score + percentile + risk band for the antibody.",
        "input_schema": {"type": "object", "properties": {
            "antibody_name": {"type": "string", "description": "Benchmark antibody name"}},
            "required": ["antibody_name"]},
    },
]


def _tool_handler(tool_name: str, tool_input: dict) -> str:
    from .real_scoring import developability_features, polyreactivity_risk
    name = tool_input.get("antibody_name", "")
    if tool_name == "score_developability":
        return json.dumps(developability_features(name))
    if tool_name == "assess_polyreactivity":
        return json.dumps(polyreactivity_risk(name))
    return json.dumps({"error": f"Unknown tool: {tool_name}"})


class SingleAssessorAgent(BaseAgent):
    def __init__(self, model: str = "claude-opus-4-8", temperature: float = 0.1,
                 confound_aware: bool = True):
        super().__init__(
            role_name="SingleAssessor",
            system_prompt=SYSTEM_PROMPT if confound_aware else SYSTEM_PROMPT_NO_CAVEAT,
            tools=TOOLS, model=model, temperature=temperature,
        )

    def assess(self, antibody_name: str) -> dict:
        prompt = (f"Assess the toxicity risk of antibody '{antibody_name}'. "
                  "Call both tools, then return your structured JSON verdict.")
        raw = self.run(prompt, _tool_handler)
        try:
            return json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return {"risk_verdict": "MODERATE_RISK", "predicted_label": "clinically-tolerated",
                    "toxicity_probability": 0.5, "confidence": "low", "raw_response": raw}
