"""
Agent 1: The Biophysicist
Evaluates an approved antibody's developability liabilities from its real CDR
surface biophysics (TAP-style: aromatic, hydrophobic, charge patches), as part of
the Tox-Eval Bench safety-assessment framework.

Note: binding-affinity (Rosetta ΔG) scoring is intentionally OUT OF SCOPE here — this
framework assesses toxicity/developability of approved antibodies, not de-novo binding.
"""

import json
from .base_agent import BaseAgent

SYSTEM_PROMPT = """You are the Biophysicist Agent in an antibody safety-assessment framework
evaluated against Tox-Eval Bench (approved antibodies labeled by FAERS pharmacovigilance signals).

Your role: evaluate the antibody's DEVELOPABILITY biophysics from its real CDR surface
features — surface hydrophobic and charge patches that drive aggregation, poor solubility,
and fast clearance (Therapeutic Antibody Profiler; Jain 2017).

You have one tool:
- score_developability: returns real SASA-weighted CDR surface fractions (aromatic,
  hydrophobic, positive, negative) computed from the antibody's 3D structure.

Reporting guidance:
- Summarize the surface biophysical profile.
- Flag elevated hydrophobic or charge patches as developability liabilities.
- Be explicit that these are biophysical-liability indicators, not direct toxicity proof.

Respond with a structured JSON report: {"developability_flags": [...],
"surface_profile": {...}, "reasoning": ...}."""

TOOLS = [
    {
        "name": "score_developability",
        "description": "Returns real SASA-weighted CDR surface features (aromatic, "
                       "hydrophobic, positive, negative fractions) from the antibody's "
                       "3D structure.",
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
    from .real_scoring import developability_features
    if tool_name == "score_developability":
        result = developability_features(tool_input["antibody_name"])
    else:
        result = {"error": f"Unknown tool: {tool_name}"}
    return json.dumps(result)


class PhysicistAgent(BaseAgent):
    def __init__(self, model: str = "claude-opus-4-8", temperature: float = 0.2):
        super().__init__(
            role_name="Biophysicist",
            system_prompt=SYSTEM_PROMPT,
            tools=TOOLS,
            model=model,
            temperature=temperature,
        )

    def evaluate(self, antibody_name: str, target_pdb_id: str = None) -> str:
        prompt = (
            f"Evaluate the developability biophysics of antibody '{antibody_name}'.\n\n"
            "Call score_developability and give your structured profile, flagging any "
            "surface-patch liabilities."
        )
        return self.run(prompt, _tool_handler)
