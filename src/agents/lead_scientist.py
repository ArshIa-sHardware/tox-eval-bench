"""
Agent 3: The Lead Scientist
Arbitrates the Biophysicist and Toxicologist reports into a single antibody
safety-risk verdict for the Tox-Eval Bench framework.

Predicts whether an approved antibody is more likely to carry a confirmed
pharmacovigilance (FAERS) toxicity signal vs. be clinically tolerated, integrating
developability biophysics and polyreactivity risk — WITH explicit uncertainty, since
the benchmark shows structural features are suggestive and partly class-confounded.
"""

import json
from .base_agent import BaseAgent

_BASE = """You are the Lead Scientist Agent — the final arbitrator in an antibody
safety-assessment framework evaluated against Tox-Eval Bench (approved antibodies labeled by
real-world FAERS pharmacovigilance signals: FAERS-signal-confirmed vs clinically-tolerated).

You receive structured reports from:
- The Biophysicist (developability surface profile)
- The Toxicologist (polyreactivity / off-target risk)

Your job: integrate both into a single risk verdict for whether this antibody is more likely
FAERS-signal-confirmed (higher toxicity risk) or clinically-tolerated.

Decision bands:
  HIGH_RISK     → elevated polyreactivity AND developability liabilities
  MODERATE_RISK → mixed / borderline signals
  LOW_RISK      → low polyreactivity and clean surface profile
"""

_CAVEAT = """
CRITICAL HONESTY CONSTRAINT (from the benchmark's own findings): structural features are
SUGGESTIVE, NOT decisive. They are partly confounded by therapeutic class (immuno-oncology
antibodies are toxic by mechanism regardless of structure). You must:
- Give a calibrated probability, not a false-certain verdict.
- Lower your confidence when the only signal is structural.
- Never claim structure alone proves clinical toxicity.
"""

_FORMAT = """
Output a JSON object:
  risk_verdict: "HIGH_RISK" | "MODERATE_RISK" | "LOW_RISK"
  predicted_label: "FAERS-signal-confirmed" | "clinically-tolerated"
  toxicity_probability: float (0-1)
  rationale: str
  biophysicist_summary: str
  toxicologist_summary: str
  confidence: "low" | "medium" | "high" """

SYSTEM_PROMPT = _BASE + _CAVEAT + _FORMAT
SYSTEM_PROMPT_NO_CAVEAT = _BASE + _FORMAT

TOOLS = []   # Lead Scientist reasons over the two reports; no external tool calls


class LeadScientistAgent(BaseAgent):
    def __init__(self, model: str = "claude-opus-4-8", temperature: float = 0.1,
                 confound_aware: bool = True):
        super().__init__(
            role_name="LeadScientist",
            system_prompt=SYSTEM_PROMPT if confound_aware else SYSTEM_PROMPT_NO_CAVEAT,
            tools=TOOLS,
            model=model,
            temperature=temperature,
        )

    def arbitrate(
        self,
        antibody_name: str,
        physicist_report: str,
        toxicologist_report: str,
        debate_round: int = 1,
    ) -> dict:
        prompt = (
            f"Antibody: {antibody_name}\n\n"
            f"--- BIOPHYSICIST REPORT ---\n{physicist_report}\n\n"
            f"--- TOXICOLOGIST REPORT ---\n{toxicologist_report}\n\n"
            "Integrate both reports and return your structured JSON risk verdict, "
            "with a calibrated toxicity_probability and honest confidence."
        )

        def no_tools(name, inp):
            return ""

        raw = self.run(prompt, no_tools)
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            return json.loads(raw[start:end])
        except (ValueError, json.JSONDecodeError):
            return {
                "risk_verdict": "MODERATE_RISK",
                "predicted_label": "clinically-tolerated",
                "toxicity_probability": 0.5,
                "rationale": "Failed to parse structured output.",
                "confidence": "low",
                "raw_response": raw,
            }
