"""Configuration and single-source-of-truth prompt builders."""

from .prompts import (
    DEFAULT_BASE_MODEL,
    PART1_SYSTEM_PROMPT,
    PART1_SYSTEM_PROMPT_THINK,
    PART1_USER_TEMPLATE,
    PART2_SYSTEM_PROMPT,
    PART2_SYSTEM_PROMPT_THINK,
    PART2_USER_TEMPLATE,
    build_messages,
    build_submission_config,
    format_assistant_target,
)

__all__ = [
    "DEFAULT_BASE_MODEL",
    "PART1_SYSTEM_PROMPT",
    "PART1_SYSTEM_PROMPT_THINK",
    "PART1_USER_TEMPLATE",
    "PART2_SYSTEM_PROMPT",
    "PART2_SYSTEM_PROMPT_THINK",
    "PART2_USER_TEMPLATE",
    "build_messages",
    "build_submission_config",
    "format_assistant_target",
]
