"""
Base agent class — wraps the Anthropic API with tool use for all three agents.
"""

import os
import json
from typing import Any
import anthropic


class BaseAgent:
    """
    Wraps a Claude model with a defined role, system prompt, and tool set.
    All three specialist agents (Physicist, Toxicologist, Lead Scientist) inherit from this.
    """

    def __init__(
        self,
        role_name: str,
        system_prompt: str,
        tools: list[dict],
        model: str = "claude-opus-4-8",
        temperature: float = 0.2,
    ):
        self.role_name = role_name
        self.system_prompt = system_prompt
        self.tools = tools
        self.model = model
        self.temperature = temperature
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def run(self, user_message: str, tool_handler: callable) -> str:
        """
        Run the agent on a user message with agentic tool-use loop.
        tool_handler(tool_name, tool_input) -> tool_result_str
        """
        messages = [{"role": "user", "content": user_message}]

        while True:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                temperature=self.temperature,
                system=self.system_prompt,
                tools=self.tools,
                messages=messages,
            )

            # Collect any text output
            text_blocks = [b.text for b in response.content if b.type == "text"]

            if response.stop_reason == "end_turn":
                return "\n".join(text_blocks)

            if response.stop_reason == "tool_use":
                # Append assistant message with tool use blocks
                messages.append({"role": "assistant", "content": response.content})

                # Execute each tool and collect results
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = tool_handler(block.name, block.input)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": str(result),
                        })

                messages.append({"role": "user", "content": tool_results})
            else:
                # Unexpected stop reason — return whatever text we have
                return "\n".join(text_blocks)
