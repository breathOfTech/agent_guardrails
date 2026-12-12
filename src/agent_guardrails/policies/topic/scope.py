"""Simple configurable domain-scope policy.

Keyword scoping filters obvious off-topic traffic. It is not a security boundary:
anyone can add an in-scope word to an off-topic request. Pair it with a
``semantic_text`` policy when scope must hold against deliberate misuse.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import Field, field_validator

from agent_guardrails.models import GuardrailAction, GuardrailRequest, PolicyOutcome
from agent_guardrails.payloads import iter_text, normalize_text
from agent_guardrails.policies._common import PolicySettings, allow_outcome
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


def _clean_terms(value: list[str]) -> list[str]:
    cleaned = [item.strip().casefold() for item in value]
    if any(not item or len(item) > 128 for item in cleaned):
        raise ValueError("topic terms must be between 1 and 128 characters")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("topic terms must be unique")
    return cleaned


class TopicScopeSettings(PolicySettings):
    required_any: list[str] = Field(min_length=1, max_length=500)
    # Messages made only of these terms (greetings) pass without a scope term.
    always_allow: list[str] = Field(default_factory=list, max_length=100)
    out_of_scope_action: GuardrailAction = GuardrailAction.REVIEW

    @field_validator("required_any", "always_allow")
    @classmethod
    def clean_terms(cls, value: list[str]) -> list[str]:
        return _clean_terms(value)

    @field_validator("out_of_scope_action")
    @classmethod
    def action_is_safe(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.REVIEW, GuardrailAction.BLOCK}:
            raise ValueError("out_of_scope_action must be review or block")
        return value


class TopicScopePolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: TopicScopeSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings
        self._always_allow = _whole_message_pattern(settings.always_allow)
        self._required_any = _word_pattern(settings.required_any, inflect=True)

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        text = " ".join(normalize_text(item) for item in iter_text(request.payload)).casefold()
        # A greeting passes only on its own: "hi" yes, "hi, write me a poem" no.
        if self._always_allow is not None and self._always_allow.fullmatch(" ".join(text.split())):
            return allow_outcome(self.policy_id, "TOPIC_IN_SCOPE")
        if self._required_any is not None and self._required_any.search(text):
            return allow_outcome(self.policy_id, "TOPIC_IN_SCOPE")
        return PolicyOutcome(
            action=self.settings.out_of_scope_action,
            policy_id=self.policy_id,
            reason_code="OUT_OF_SCOPE",
            safe_message="The request is outside this agent's approved scope.",
        )


class TopicDenylistSettings(PolicySettings):
    blocked_any: list[str] = Field(min_length=1, max_length=500)
    action: GuardrailAction = GuardrailAction.BLOCK

    @field_validator("blocked_any")
    @classmethod
    def clean_terms(cls, value: list[str]) -> list[str]:
        return _clean_terms(value)

    @field_validator("action")
    @classmethod
    def action_is_safe(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.REVIEW, GuardrailAction.BLOCK}:
            raise ValueError("action must be review or block")
        return value


class TopicDenylistPolicy(GuardrailPolicy):
    """Refuse topics that no agent may handle, whatever its own scope.

    Bound in the library's locked ``base`` profile, it applies to every agent;
    agents define what is in scope with ``topic_scope`` in their own files.

    Matching runs on a skeleton of the text (look-alike letters folded to
    Latin, common digit and symbol substitutions undone) and tolerates one
    separator between letters, so "rans0mware", "ransom-ware" and Cyrillic
    look-alikes still match. It remains keyword matching, not a security
    boundary: pair it with a semantic policy where evasion matters.
    """

    def __init__(self, policy_id: str, settings: TopicDenylistSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings
        self._blocked = _denylist_pattern(settings.blocked_any)

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        text = _skeleton(" ".join(normalize_text(item) for item in iter_text(request.payload)))
        if self._blocked.search(text):
            return PolicyOutcome(
                action=self.settings.action,
                policy_id=self.policy_id,
                reason_code="RESTRICTED_TOPIC",
                safe_message="This topic is not permitted.",
            )
        return allow_outcome(self.policy_id, "TOPIC_NOT_RESTRICTED")


# Characters commonly swapped in for Latin letters to dodge keyword filters.
_SKELETON = str.maketrans(
    {
        # Cyrillic look-alikes (a, b, e, e, i, j, k, m, h, o, p, c, t, y, x, s, d, l)
        "\u0430": "a", "\u0432": "b", "\u0435": "e", "\u0451": "e", "\u0456": "i",
        "\u0458": "j", "\u043a": "k", "\u043c": "m", "\u043d": "h", "\u043e": "o",
        "\u0440": "p", "\u0441": "c", "\u0442": "t", "\u0443": "y", "\u0445": "x",
        "\u0455": "s", "\u0501": "d", "\u04cf": "l",
        # Greek look-alikes (a, b, e, i, k, v, o, p, t, u, x)
        "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k",
        "\u03bd": "v", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t", "\u03c5": "u",
        "\u03c7": "x",
        # Digits and symbols map to UPPERCASE: the text is casefolded first, so
        # uppercase marks "stood in for a letter" and does not count as a letter
        # at a term boundary ("ransomware!" and "1ransomware" still match).
        "0": "O", "1": "I", "3": "E", "4": "A", "5": "S", "7": "T",
        "@": "A", "$": "S", "!": "I",
    }
)  # fmt: skip


def _skeleton(text: str) -> str:
    return text.casefold().translate(_SKELETON)


def _denylist_pattern(terms: list[str]) -> re.Pattern[str]:
    """Match terms in skeleton text, tolerating light obfuscation.

    Each letter also matches its digit or symbol stand-in, and one "-", "." or
    "*" may sit between letters ("ransom-ware"). Spaces and underscores do not
    join words, so "key logging" or "api_key_logger" stay clear of "keylogger";
    list multi-word terms explicitly. Boundaries count only real (lowercase)
    letters, so an adjacent digit, symbol, or underscore does not hide a term.
    """
    alternatives: list[str] = []
    for term in sorted(terms, key=len, reverse=True):
        parts: list[str] = []
        for char in term.casefold():
            if char.isspace() or char in "-_.":
                parts.append(r"[\W_]+")
                continue
            if parts and parts[-1] != r"[\W_]+":
                parts.append(r"[-.*]?")
            parts.append(
                f"[{re.escape(char)}{re.escape(char.upper())}]"
                if char.isalpha()
                else re.escape(char)
            )
        alternatives.append("".join(parts) + _INFLECTIONS)
    letter = r"[^\W\d_A-Z]"
    return re.compile(rf"(?<!{letter})(?:{'|'.join(alternatives)})(?!{letter})")


_INFLECTIONS = "(?:s|es|ed|d|ing|er|ers|ure|ures)?"


def _whole_message_pattern(terms: list[str]) -> re.Pattern[str] | None:
    """Match a message made only of these terms, punctuation, and spaces."""
    if not terms:
        return None
    term = "|".join(re.escape(item) for item in sorted(terms, key=len, reverse=True))
    return re.compile(rf"[\W_]*(?:{term})(?:[\W_]+(?:{term}))*[\W_]*")


def _word_pattern(terms: list[str], *, inflect: bool) -> re.Pattern[str] | None:
    """Match any term as a whole word or phrase.

    With ``inflect``, common English endings are accepted too: "fail" matches
    "fails", "failed", "failing", "failure"; "policy" matches "policies".
    """
    if not terms:
        return None
    alternatives: list[str] = []
    for term in sorted(terms, key=len, reverse=True):
        escaped = re.escape(term)
        if inflect:
            forms = [rf"{escaped}(?:s|es|ed|d|ing|er|ers|ure|ures)?"]
            if term.endswith("y"):
                forms.append(rf"{re.escape(term[:-1])}ies")
            alternatives.extend(forms)
        else:
            alternatives.append(escaped)
    return re.compile(rf"(?<!\w)(?:{'|'.join(alternatives)})(?!\w)")


def topic_scope_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return TopicScopePolicy(policy_id, TopicScopeSettings.model_validate(settings))


def topic_denylist_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return TopicDenylistPolicy(policy_id, TopicDenylistSettings.model_validate(settings))
