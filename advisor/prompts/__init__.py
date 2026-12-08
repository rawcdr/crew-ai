"""Prompt templates for LOGPULSE Advisor Agent."""

from advisor.prompts.incident_analysis import (
    ADVISOR_QA_SYSTEM_PROMPT,
    ADVISOR_SYSTEM_PROMPT,
    build_incident_prompt_payload,
    render_user_prompt,
)

__all__ = [
    "ADVISOR_QA_SYSTEM_PROMPT",
    "ADVISOR_SYSTEM_PROMPT",
    "build_incident_prompt_payload",
    "render_user_prompt",
]
