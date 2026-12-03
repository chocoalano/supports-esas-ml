"""Log sanitising. Applied where logs are written (the engine host) and again where they are shown."""

from __future__ import annotations

import re

MASK = "***"

_PATTERNS = [
    # header / env-style assignments: X-API-Key: abc, FSA_API_KEYS=lbl:abc, password=..., token=...
    re.compile(
        r"(?i)((?:x-api-key|authorization|api[_-]?keys?|secret|passwd|password|token|"
        r"fsa_api_keys|fsa_challenge_secret)[\"']?\s*[:=]\s*[\"']?)(?:bearer\s+)?([^\s\"',;&}\]]+)"
    ),
    re.compile(r"(?i)(bearer\s+)([A-Za-z0-9._~+/=-]{8,})"),
    re.compile(r"(?i)([?&](?:api_?key|token|key|password)=)([^&\s]+)"),
]


class Sanitizer:
    """Pattern masking plus exact masking of secret values this process knows about."""

    def __init__(self, secrets: list[str] | None = None) -> None:
        self._secrets: list[str] = []
        self.add_secrets(secrets or [])

    def add_secrets(self, values: list[str]) -> None:
        for value in values:
            if value and len(value) >= 6 and value not in self._secrets:
                self._secrets.append(value)
        self._secrets.sort(key=len, reverse=True)

    def clean(self, text: str) -> str:
        for secret in self._secrets:
            if secret in text:
                text = text.replace(secret, MASK)
        for pattern in _PATTERNS:
            text = pattern.sub(lambda m: m.group(1) + MASK, text)
        return text
