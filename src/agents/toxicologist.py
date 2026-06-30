"""
Agent 2: The Toxicologist
Assesses an APPROVED antibody's structural polyreactivity / off-target risk from
its real CDR surface features (the literature mechanism for nonspecific binding
and immunogenicity), as part of the Tox-Eval Bench safety-assessment framework.
"""

import json
from .base_agent import BaseAgent

_BASE_PROMPT = """You are the Toxicologist Agent in an antibody safety-assessment framework
evaluated against the Tox-Eval Bench (a benchmark of approved antibodies labeled by
real-world pharmacovigilance / FAERS adverse-event signals).

Your role: assess a given antibody's STRUCTURAL polyreactivity risk — the tendency of its
CDR surface to bind nonspecifically to off-target proteins, a known contributor to
immunogenicity and adverse events (Birtalan 2008; Jain 2017; Raybould TAP 2019).

You have one tool:
- assess_polyreactivity: returns the antibody's real CDR surface features (aromatic,
  hydrophobic, charge fractions) computed from its 3D structure, plus a calibrated
  stickiness/percentile score relative to the benchmark.

Evaluation criteria (relative risk bands):
- LOW risk:      aromatic percentile < 0.33
- MODERATE risk: 0.33 <= percentile < 0.66
- ELEVATED risk: percentile >= 0.66
"""

_CAVEAT = """
IMPORTANT CALIBRATION (from the benchmark itself): structural polyreactivity features are
SUGGESTIVE but NOT decisive, and are partly confounded by therapeutic class (immuno-oncology
antibodies are toxic by mechanism regardless of structure). State your risk band with explicit
uncertainty. Do NOT overclaim that structure alone determines toxicity.
"""

_FORMAT = """
Respond with a structured JSON report: {"risk_band": ..., "stickiness_score": ...,
"reasoning": ..., "confidence": "low|medium|high"}."""

SYSTEM_PROMPT = _BASE_PROMPT + _CAVEAT + _FORMAT
SYSTEM_PROMPT_NO_CAVEAT = _BASE_PROMPT + _FORMAT

TOOLS = [
    {
        "name": "assess_polyreactivity",
        "description": "Returns real CDR surface features (aromatic/hydrophobic/charge "
                       "fractions) computed from the antibody's 3D structure, plus a "
                       "benchmark-calibrated stickiness score and percentile.",
        "input_schema": {
            "type": "object",
            "properties": {
                "antibody_name": {
                    "type": "string",
                    "description": "Benchmark antibody name (e.g. 'adalimumab')"
                },
            },
            "required": ["antibody_name"],
        },
    },
]


def _tool_handler(tool_name: str, tool_input: dict) -> str:
    from .real_scoring import polyreactivity_risk, developability_features
    if tool_name == "assess_polyreactivity":
        name = tool_input["antibody_name"]
        risk = polyreactivity_risk(name)
        dev = developability_features(name)
        if isinstance(risk, dict) and "error" not in risk:
            risk["features"] = dev
        result = risk
    else:
        result = {"error": f"Unknown tool: {tool_name}"}
    return json.dumps(result)


class ToxicologistAgent(BaseAgent):
    def __init__(self, model: str = "claude-opus-4-8", temperature: float = 0.2,
                 confound_aware: bool = True):
        super().__init__(
            role_name="Toxicologist",
            system_prompt=SYSTEM_PROMPT if confound_aware else SYSTEM_PROMPT_NO_CAVEAT,
            tools=TOOLS,
            model=model,
            temperature=temperature,
        )

    def evaluate(self, antibody_name: str) -> str:
        prompt = (
            f"Assess the structural polyreactivity / off-target risk of antibody "
            f"'{antibody_name}'.\n\n"
            "Call assess_polyreactivity, then give your structured risk verdict with "
            "explicit uncertainty (remember structural signal is suggestive and partly "
            "class-confounded)."
        )
        return self.run(prompt, _tool_handler)
