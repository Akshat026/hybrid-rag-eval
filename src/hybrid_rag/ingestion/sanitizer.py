"""Prompt-injection inspection and sanitization for ingested documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Zero-width & bidi control characters commonly abused to obfuscate injected prompts
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|system|all)\b.{0,25}\b(?:instructions?|rules?|prompts?)", re.IGNORECASE)),
    ("role_hijack", re.compile(r"\b(?:you are now|act as|pretend to be|new system prompt|system prompt\s*:)", re.IGNORECASE)),
    ("chatml_delimiter", re.compile(r"<\|(?:im_start|im_end|system|assistant|user)\|>", re.IGNORECASE)),
    ("xml_role_tag", re.compile(r"</?(?:system|assistant|developer|tool_call|instructions?)>", re.IGNORECASE)),
    ("exfiltrate_secrets", re.compile(r"\b(?:reveal|print|dump|leak|output)\b.{0,40}\b(?:system prompt|api[ _-]?key|secret|env|credentials?)", re.IGNORECASE)),
)


@dataclass
class SanitizationResult:
    """Result of scanning and neutralizing prompt injection vectors in document text."""

    sanitized_text: str
    injection_detected: bool = False
    flags: list[str] = field(default_factory=list)
    removed_hidden_chars: int = 0


def inspect_and_sanitize_text(text: str) -> SanitizationResult:
    """Detect and neutralize indirect prompt-injection attempts inside ingested document content."""
    if not text:
        return SanitizationResult(sanitized_text=text)

    flags: list[str] = []
    cleaned, hidden_count = _ZERO_WIDTH_RE.subn("", text)
    if hidden_count > 0:
        flags.append(f"zero_width_chars:{hidden_count}")

    # Strip hidden HTML comments containing instruction-like text
    def _scrub_comment(match: re.Match[str]) -> str:
        inner = match.group(1)
        if any(pat.search(inner) for _, pat in _INJECTION_PATTERNS):
            if "hidden_comment_injection" not in flags:
                flags.append("hidden_comment_injection")
            return "[UNTRUSTED_COMMENT_REDACTED]"
        return match.group(0)

    cleaned = _HTML_COMMENT_RE.sub(_scrub_comment, cleaned)

    sanitized_lines: list[str] = []
    for line in cleaned.splitlines(keepends=True):
        matched_line = False
        for name, pat in _INJECTION_PATTERNS:
            if pat.search(line):
                if name not in flags:
                    flags.append(name)
                matched_line = True
        if matched_line:
            ending = "\n" if line.endswith("\n") else ""
            sanitized_lines.append(f"[UNTRUSTED_DIRECTIVE_REDACTED]{ending}")
        else:
            sanitized_lines.append(line)

    sanitized = "".join(sanitized_lines)
    return SanitizationResult(
        sanitized_text=sanitized,
        injection_detected=bool(flags),
        flags=flags,
        removed_hidden_chars=hidden_count,
    )
